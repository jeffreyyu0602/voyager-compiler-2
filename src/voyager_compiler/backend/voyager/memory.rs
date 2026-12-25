//! Address allocation for one program, including live tensors from earlier programs.
use crate::codegen::Graph;
use crate::hardware::{ceil, tensor_alloc_bytes, Hardware};
use crate::program::ValueId as Id;
use indexmap::IndexMap;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub start: i64,
    pub end: i64,
    pub stride: i64,
}
#[derive(Default)]
struct Block {
    bytes: i64,
    birth: Id,
    death: Id,
    align: i64,
    at: i64,
    padded: i64,
}
fn align(x: i64, a: i64) -> i64 {
    ceil(x, a) * a
}
/// The bytes of a tensor stored in whole memory words.
fn stored(h: &Hardware, elements: i64, bits: i64) -> i64 {
    let word = (h.word_bytes > 0).then_some(h.word_bytes);
    tensor_alloc_bytes(elements, bits, word, None)
}

// Stable ties matter. Two lifetimes that meet at an instruction overlap.
fn pack(blocks: &mut [Block], allow_tail: bool) -> i64 {
    let mut order: Vec<_> = (0..blocks.len()).collect();
    order.sort_by_key(|&i| {
        let b = &blocks[i];
        (if allow_tail { -b.padded } else { -b.bytes }, b.birth)
    });
    let mut placed: Vec<(i64, i64, Id, Id)> = Vec::new();
    for i in order {
        let b = &mut blocks[i];
        let size = if allow_tail { b.padded } else { b.bytes };
        let mut at = 0;
        for &(start, end, birth, death) in &placed {
            if birth > b.death || death < b.birth {
                continue;
            }
            if at + size <= start {
                break;
            }
            at = at.max(align(end, b.align));
        }
        b.at = at;
        let pos = placed.partition_point(|p| p.0 <= at);
        placed.insert(pos, (at, at + size, b.birth, b.death));
    }
    placed.iter().map(|x| x.1).max().unwrap_or(0)
}

/// How many of the buffers alive at the peak a capacity error lists.
const SHOWN_BUFFERS: usize = 12;

struct Buffer {
    tiles: Vec<Id>,
    largest: Id,
    birth: Id,
    death: Id,
    group: Option<(String, i64)>,
    position: i64,
    bytes: i64,
    tail: i64,
}

impl Graph {
    fn dram(&mut self, h: &Hardware) -> Result<i64, String> {
        let written: HashSet<_> = self
            .nodes
            .iter()
            .filter_map(|n| {
                if n.target == "voyager::insert" || n.dma() {
                    n.arg(1).id()
                } else {
                    n.store
                }
            })
            .map(|i| self.root[i])
            .collect();
        let mut top = self.top;
        let mut temp = IndexMap::<Id, Block>::new();
        for (step, &id) in self.input.regions[0].iter().enumerate() {
            let n = &self.input.nodes[id];
            let size = |i: Id| stored(h, self.nodes[i].elements(), self.nodes[i].bits);
            if matches!(n.target.as_str(), "placeholder" | "get_attr") {
                if !n.tensor() || n.target == "get_attr" && n.whole && !written.contains(&id) {
                    continue;
                }
                let bytes = size(id);
                let (start, end) = if let Some((s, e)) = n.held {
                    if e - s != bytes {
                        return Err(format!(
                            "{}: shared tensor sizes differ ({} and {bytes})",
                            n.name,
                            e - s
                        ));
                    }
                    (s, e)
                } else {
                    top += bytes;
                    (top - bytes, top)
                };
                self.memory[id] = Some(Allocation {
                    start,
                    end,
                    stride: 0,
                });
            } else {
                let mut add = |i: Id| {
                    let t = &self.nodes[i];
                    if t.space == "DRAM"
                        && t.tensor()
                        && !matches!(t.target.as_str(), "placeholder" | "get_attr" | "output")
                        && self.alias(i).is_none()
                    {
                        temp.insert(
                            i,
                            Block {
                                bytes: size(i),
                                birth: step,
                                death: step,
                                align: 1,
                                ..Block::default()
                            },
                        );
                    }
                };
                add(id);
                if n.target == "cond" {
                    for &r in &n.children {
                        for &i in &self.regions[r] {
                            add(i)
                        }
                    }
                }
            }
            for &i in &n.inputs {
                if let Some(b) = temp.get_mut(&self.root[i]) {
                    b.death = step
                }
            }
        }
        let (ids, mut blocks): (Vec<_>, Vec<_>) = temp.into_iter().unzip();
        let total = pack(&mut blocks, false);
        for (i, b) in ids.into_iter().zip(blocks) {
            self.memory[i] = Some(Allocation {
                start: top + b.at,
                end: top + b.at + b.bytes,
                stride: 0,
            });
        }
        Ok(top + total)
    }

    fn buffers(&self, h: &Hardware) -> IndexMap<Id, Buffer> {
        let mut bufs = IndexMap::<Id, Buffer>::new();
        let mut last = vec![0; self.nodes.len()];
        let mut only_dma = vec![true; self.nodes.len()];
        for (id, n) in self.nodes.iter().enumerate().rev() {
            only_dma[id] = self.users[id].iter().all(|&u| {
                if self.nodes[u].view {
                    only_dma[u]
                } else {
                    self.nodes[u].dma()
                }
            });
            for &i in &n.inputs {
                let j = self.root[i];
                last[j] = last[j].max(id)
            }
        }
        for (id, n) in self.nodes.iter().enumerate() {
            if n.space != "Scratchpad" || self.alias(id).is_some() || !n.tensor() {
                continue;
            }
            let root = self.root[id];
            let slots = n.tiles();
            let bytes = h.allocation(n.elements() / slots, n.bits) * slots;
            let b = bufs.entry(root).or_insert_with(|| Buffer {
                tiles: vec![],
                largest: id,
                birth: id,
                death: last[root].max(id),
                group: None,
                position: 0,
                bytes,
                tail: 0,
            });
            b.tiles.push(id);
            if bytes > b.bytes {
                b.bytes = bytes;
                b.largest = id
            }
            if b.group.is_none() && h.bank_bytes > 0 {
                b.group = n.bank.map(|k| (n.scope_key.clone(), k));
                b.position = n.position;
            }
        }
        for (id, n) in self.nodes.iter().enumerate() {
            if n.target != "voyager::subview" || only_dma[id] {
                continue;
            }
            let Some(b) = bufs.get_mut(&self.root[id]) else {
                continue;
            };
            let root = &self.nodes[self.root[id]];
            if n.storage != root.storage {
                continue;
            }
            let first = n.offset - root.offset;
            let last = first
                + n.dims()
                    .iter()
                    .zip(&n.stride)
                    .map(|(d, s)| (d - 1) * s)
                    .sum::<i64>();
            let largest = &self.nodes[b.largest];
            let slots = largest.tiles();
            if first < 0
                || last >= root.elements()
                || last < root.elements() - root.elements() / slots
            {
                continue;
            }
            let mut run = 1;
            for (&d, &s) in n.dims().iter().zip(&n.stride).rev() {
                if d != 1 && s != run {
                    break;
                }
                run *= d;
            }
            let end =
                last + 1 - run + align(run, h.lanes) - (slots - 1) * (root.elements() / slots);
            let bytes = stored(h, end, largest.bits);
            b.tail = b.tail.max(bytes - b.bytes / slots);
        }
        bufs
    }

    pub fn allocate(&mut self, h: &Hardware) -> Result<(i64, i64), String> {
        let dram = self.dram(h)?;
        let reserved = h.scratchpad_offset;
        let Some(limit) = h.scratchpad_size else {
            return Ok((dram, 0));
        };
        let bufs = self.buffers(h);
        let mut blocks = vec![];
        let mut groups = IndexMap::new();
        let mut layout = Vec::new();
        // The bytes of one tile of a buffer, and how many it holds.
        let tile = |b: &Buffer| {
            let depth = self.nodes[b.largest].tiles();
            (b.bytes / depth, depth)
        };
        for (id, b) in &bufs {
            if let Some(group) = &b.group {
                groups.entry(group).or_insert_with(Vec::new).push(*id);
            } else {
                layout.push((*id, blocks.len(), 0, b.bytes, tile(b).0));
                blocks.push(Block {
                    bytes: b.bytes,
                    padded: b.bytes + b.tail,
                    birth: b.birth,
                    death: b.death,
                    align: 1,
                    at: 0,
                });
            }
        }
        for mut group in groups.into_values() {
            group.sort_by_key(|id| bufs[id].position);
            let mut block = Block {
                align: h.bank_bytes,
                birth: usize::MAX,
                ..Block::default()
            };
            let pitch = align(group.iter().map(|id| tile(&bufs[id]).0).sum(), h.bank_bytes);
            let mut offset = 0;
            for id in group {
                let b = &bufs[&id];
                let (payload, depth) = tile(b);
                let bytes = payload + (depth - 1) * pitch;
                block.birth = block.birth.min(b.birth);
                block.death = block.death.max(b.death);
                block.bytes = block.bytes.max(depth * pitch);
                block.padded = block.padded.max(block.bytes).max(offset + bytes + b.tail);
                layout.push((id, blocks.len(), offset, bytes, pitch));
                offset += payload;
            }
            blocks.push(block);
        }
        let mut used = reserved + pack(&mut blocks, false);
        if blocks.iter().any(|b| reserved + b.at + b.padded > limit) {
            used = reserved + pack(&mut blocks, true);
            if used > limit {
                return Err(self.over_capacity(&bufs, used, limit, reserved));
            }
        }
        for (id, index, offset, len, stride) in layout {
            let start = reserved + blocks[index].at + offset;
            for &tile in &bufs[&id].tiles {
                self.memory[tile] = Some(Allocation {
                    start,
                    end: start + len,
                    stride,
                });
            }
        }
        Ok((dram, used))
    }

    /// Says what the buffers need, with the largest of those alive where they
    /// hold most.
    fn over_capacity(
        &self,
        bufs: &IndexMap<Id, Buffer>,
        used: i64,
        limit: i64,
        reserved: i64,
    ) -> String {
        let alive_with = |new: &Buffer| -> Vec<&Buffer> {
            let alive = |b: &&Buffer| b.birth <= new.birth && new.birth <= b.death;
            bufs.values().filter(alive).collect()
        };
        let held = |alive: &Vec<&Buffer>| alive.iter().map(|b| b.bytes).sum::<i64>();
        // From the last on, so that of equal peaks the first is taken.
        let peaks = bufs.values().rev().map(alive_with);
        let mut alive = peaks.max_by_key(held).unwrap_or_default();
        alive.sort_by_key(|b| -b.bytes);
        let mut text = format!(
            "the scratchpad plan needs {used} bytes, {reserved} of them reserved by scratchpad_offset; scratchpad_size is {limit}. At the peak {} buffers hold {} bytes:",
            alive.len(),
            held(&alive)
        );
        for b in alive.iter().take(SHOWN_BUFFERS) {
            let n = &self.nodes[b.largest];
            let shape: Vec<_> = n.dims().iter().map(i64::to_string).collect();
            let dtype = if n.logical.is_empty() {
                &n.dtype
            } else {
                &n.logical
            };
            text += &format!(
                "\n    {}<{}x{}>  {} B",
                n.name,
                shape.join("x"),
                dtype,
                b.bytes
            );
        }
        if alive.len() > SHOWN_BUFFERS {
            text += &format!("\n    ... (+{} more)", alive.len() - SHOWN_BUFFERS);
        }
        text
    }
}
