//! Sorted merge-join of two VCF streams on (CHROM, POS, REF, ALT). Matched record pairs are
//! handed to the caller in batches for parallel analysis.

use anyhow::{Context, Result, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use std::path::Path;

use crate::input::{Cursor, Header, LineRef, open_vcf};
use crate::record::Record;

type Key = (u32, u64);

#[derive(Debug, Clone, Default)]
pub struct JoinStats {
    pub matched: u64,
    pub only_ref: u64,
    pub only_test: u64,
    pub only_ref_imputed: u64,
    pub only_test_imputed: u64,
    pub allele_mismatch: u64,
    /// Matched markers skipped because they were not in the `restrict` set.
    pub outside_restrict: u64,
    pub shared_samples: usize,
    pub samples_ref: usize,
    pub samples_test: usize,
}

/// Column pairs `(ref index, test index)` and names of the samples present in both files.
pub struct Samples {
    pub pairs: Vec<(u32, u32)>,
    pub names: Vec<String>,
    pub is_identity: bool,
}

pub struct Joined {
    pub stats: JoinStats,
    pub header_ref: Header,
    pub header_test: Header,
}

/// Contig ranks: header `##contig` order first, then order of first appearance.
#[derive(Default)]
struct ContigOrder(FxHashMap<Vec<u8>, u32>);

impl ContigOrder {
    fn rank(&mut self, chrom: &[u8]) -> u32 {
        if let Some(&r) = self.0.get(chrom) {
            return r;
        }
        let r = self.0.len() as u32;
        self.0.insert(chrom.to_vec(), r);
        r
    }
}

/// One input with a one-record lookahead.
struct Side {
    cursor: Cursor,
    ahead: Option<(LineRef, Key)>,
}

impl Side {
    fn fill(&mut self, contigs: &mut ContigOrder) -> Result<()> {
        if self.ahead.is_some() {
            return Ok(());
        }
        let Some(line) = self.cursor.peek()? else { return Ok(()) };
        self.cursor.advance();
        let rec = Record::parse(line.bytes())
            .with_context(|| format!("{}: malformed VCF record", self.cursor.label))?;
        let key = (contigs.rank(rec.chrom), rec.pos);
        if key < self.cursor.last_key {
            let chrom = String::from_utf8_lossy(rec.chrom);
            if key.0 == self.cursor.last_key.0 {
                bail!("{}: positions are not sorted at {chrom}:{}", self.cursor.label, rec.pos);
            }
            bail!(
                "{}: contig {chrom} appears after a contig that the other file (or a ##contig header) \
                 orders later; both files must list contigs in the same order",
                self.cursor.label
            );
        }
        self.cursor.last_key = key;
        self.ahead = Some((line, key));
        Ok(())
    }

    fn key(&mut self, contigs: &mut ContigOrder) -> Result<Option<Key>> {
        self.fill(contigs)?;
        Ok(self.ahead.as_ref().map(|(_, k)| *k))
    }

    /// All records at the next key.
    fn take_group(&mut self, contigs: &mut ContigOrder) -> Result<Vec<LineRef>> {
        let mut group = Vec::with_capacity(1);
        let Some(key) = self.key(contigs)? else { return Ok(group) };
        while self.key(contigs)? == Some(key) {
            group.push(self.ahead.take().unwrap().0);
        }
        Ok(group)
    }
}

fn count_imputed(lines: &[LineRef]) -> u64 {
    lines.iter().filter(|l| Record::parse(l.bytes()).is_some_and(|r| r.is_imputed())).count() as u64
}

/// Stream-joins `ref_path` and `test_path` and calls `on_batch` with up to `batch` matched
/// pairs at a time. With `restrict`, only markers whose key hash is in the set are kept;
/// with `keys_out`, the key hashes of all matched markers are recorded.
pub fn join(
    ref_path: &Path,
    test_path: &Path,
    batch: usize,
    restrict: Option<&FxHashSet<u64>>,
    mut keys_out: Option<&mut FxHashSet<u64>>,
    mut on_batch: impl FnMut(&Samples, Vec<(LineRef, LineRef)>) -> Result<()>,
) -> Result<Joined> {
    let vr = open_vcf(ref_path)?;
    let vt = open_vcf(test_path)?;
    let test_col: FxHashMap<&str, u32> =
        vt.header.samples.iter().enumerate().map(|(i, s)| (s.as_str(), i as u32)).collect();
    let (pairs, names): (Vec<(u32, u32)>, Vec<String>) = vr
        .header
        .samples
        .iter()
        .enumerate()
        .filter_map(|(i, s)| test_col.get(s.as_str()).map(|&j| ((i as u32, j), s.clone())))
        .unzip();
    let is_identity = pairs.len() == vr.header.samples.len()
        && pairs.len() == vt.header.samples.len()
        && pairs.iter().enumerate().all(|(i, &(r, t))| r as usize == i && t as usize == i);
    let samples = Samples {
        pairs,
        names,
        is_identity,
    };
    if samples.pairs.is_empty() {
        bail!("no shared sample IDs between {} and {}", ref_path.display(), test_path.display());
    }
    let mut stats = JoinStats {
        shared_samples: samples.pairs.len(),
        samples_ref: vr.header.samples.len(),
        samples_test: vt.header.samples.len(),
        ..Default::default()
    };
    let mut contigs = ContigOrder::default();
    for c in vr.header.contigs.iter().chain(&vt.header.contigs) {
        contigs.rank(c.as_bytes());
    }
    let mut r = Side {
        cursor: Cursor::new(vr.chunks, ref_path.display().to_string()),
        ahead: None,
    };
    let mut t = Side {
        cursor: Cursor::new(vt.chunks, test_path.display().to_string()),
        ahead: None,
    };
    let mut pending = Vec::with_capacity(batch);

    loop {
        let (kr, kt) = (r.key(&mut contigs)?, t.key(&mut contigs)?);
        let take_ref = kr.is_some() && kt.is_none_or(|kt| kr.unwrap() <= kt);
        let take_test = kt.is_some() && kr.is_none_or(|kr| kt.unwrap() <= kr);
        let gr = if take_ref { r.take_group(&mut contigs)? } else { Vec::new() };
        let gt = if take_test { t.take_group(&mut contigs)? } else { Vec::new() };
        if gr.is_empty() && gt.is_empty() {
            break;
        }
        if gt.is_empty() {
            stats.only_ref += gr.len() as u64;
            stats.only_ref_imputed += count_imputed(&gr);
            continue;
        }
        if gr.is_empty() {
            stats.only_test += gt.len() as u64;
            stats.only_test_imputed += count_imputed(&gt);
            continue;
        }
        let mut used = vec![false; gt.len()];
        for x in gr {
            let rx = Record::parse(x.bytes()).context("malformed record")?;
            let hit = gt.iter().enumerate().position(|(j, y)| {
                !used[j] && Record::parse(y.bytes()).is_some_and(|ry| ry.refa == rx.refa && ry.alt == rx.alt)
            });
            let Some(j) = hit else {
                stats.allele_mismatch += 1;
                continue;
            };
            used[j] = true;
            let h = rx.key_hash();
            if restrict.is_some_and(|set| !set.contains(&h)) {
                stats.outside_restrict += 1;
                continue;
            }
            if let Some(keys) = keys_out.as_deref_mut() {
                keys.insert(h);
            }
            stats.matched += 1;
            pending.push((x, gt[j].clone()));
            if pending.len() >= batch {
                on_batch(&samples, std::mem::replace(&mut pending, Vec::with_capacity(batch)))?;
            }
        }
        let unused: Vec<LineRef> = gt.into_iter().zip(used).filter(|(_, u)| !u).map(|(y, _)| y).collect();
        stats.only_test += unused.len() as u64;
        stats.only_test_imputed += count_imputed(&unused);
    }
    if !pending.is_empty() {
        on_batch(&samples, pending)?;
    }
    Ok(Joined {
        stats,
        header_ref: vr.header,
        header_test: vt.header,
    })
}
