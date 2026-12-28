//! Which of the kernels that a program could have it gets: a 0/1 program, solved exactly but for
//! `WORTH_MORE`.
//!
//! * An op that is not copied is computed by one chosen way; a copied one by all that read it.
//! * What a chosen way reads another one gives, or a move of the CPU.
use super::ways::{Given, Link, Way};
use crate::codegen::ir::module::OpId;
use highs::{Col, HighsSolutionStatus, RowProblem, Sense};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// The share by which a choice has to be better than another one to be worth the search.
pub const WORTH_MORE: f64 = 1e-4;
/// The solver takes costs of up to this size without a loss.
const LARGEST_COST: f64 = 1e4;
/// The whole ways are looked for among those that make the choice worse by at most such a share
/// of what they cost: the first of these, then the next, as long as more ways can help.
const SHARES: [f64; 4] = [1e-4, 1e-3, 1e-2, f64::INFINITY];
/// But never among more than this: such a question takes minutes and rarely gains.
const MOST_AT_ONCE: usize = 12_000;
/// How much work the solver has for one region. A solution takes its steps, each times the size of
/// its program. Work and not time, so that two runs make the same kernels.
const MOST_WORK: f64 = 1e11;
/// So many steps are what whole ways take beside those that are counted.
const STEPS_BESIDE: f64 = 1e3;
/// What a step takes where parts of ways are allowed, against one for whole ways.
const PARTS_STEP: f64 = 0.05;
/// How many cases a choice of whole ways tells apart at most, times the size of its program.
const MOST_CASES: usize = 20_000_000;
/// How much of a way counts as chosen where parts are allowed.
const SOME: f64 = 1e-6;

/// Ways that wait for each other: what the second waits for the first for, and so on; the first
/// waits for the last.
pub type Circle = Vec<Link>;

/// What a cycle and a byte of DRAM traffic count.
pub type Weights = [f64; 2];

/// What is known of the best choice before it is made: it costs no less than that.
pub struct Outlook {
    pub cost: f64,
    /// By way, by how much a choice with it is worse, at least: as a share of what the way costs.
    pub excess: Vec<f64>,
}

/// The work that the solver has left.
pub struct Budget(Cell<f64>);

impl Default for Budget {
    fn default() -> Self {
        Self(Cell::new(MOST_WORK))
    }
}

/// The ways, and what is to be least.
struct Program<'w> {
    budget: &'w Budget,
    ways: &'w [Way],
    circles: Vec<Circle>,
    /// By way.
    costs: Vec<f64>,
}

struct Solved {
    cost: f64,
    /// By way, how much of it is chosen.
    taken: Vec<f64>,
    /// By way, by how much a choice with it is worse, at least.
    excess: Vec<f64>,
}

impl Solved {
    /// The ways that are chosen as a whole.
    fn whole(&self) -> Vec<usize> {
        let taken = self.taken.iter().enumerate();
        let taken = taken.filter(|(_, &taken)| taken > 0.5);
        taken.map(|(way, _)| way).collect()
    }
}

/// None if the ways do not make the program, or the budget is used up.
pub fn outlook(
    ways: &[Way],
    circles: &[Circle],
    weights: Weights,
    budget: &Budget,
) -> Option<Outlook> {
    let all: Vec<usize> = (0..ways.len()).collect();
    let program = Program::new(ways, circles, weights, budget);
    let parts = program.solve(&all, false, None)?;
    let excess = all.iter().map(|&way| program.excess_share(&parts, way));
    Some(Outlook {
        cost: parts.cost,
        excess: excess.collect(),
    })
}

/// The choice that costs the least, by the places of its ways. None if the budget is used up
/// before.
///
/// * `known`: a choice to start from.
/// * `circles`: no such ones are chosen.
pub fn best(
    ways: &[Way],
    known: &[usize],
    circles: &mut Vec<Circle>,
    weights: Weights,
    budget: &Budget,
) -> Option<Vec<usize>> {
    let mut taken = vec![0.; ways.len()];
    known.iter().for_each(|&way| taken[way] = 1.);
    let mut program = Program::new(ways, circles, weights, budget);
    let best = program.best(&taken);
    *circles = program.circles;
    best.map(|best| best.whole())
}

impl<'w> Program<'w> {
    fn new(
        ways: &'w [Way],
        circles: &[Circle],
        [cycle, byte]: Weights,
        budget: &'w Budget,
    ) -> Self {
        // Each kernel counts as a cycle, so that of equal choices the one with the fewest is
        // taken.
        let cost = |way: &Way| {
            let cycles = way.cost.cycles + i64::from(!way.on_cpu);
            cycle * cycles as f64 + byte * way.cost.dram_bytes as f64
        };
        Self {
            budget,
            ways,
            circles: circles.to_vec(),
            costs: ways.iter().map(cost).collect(),
        }
    }

    /// By how much a choice with a way is worse, as a share of what the way costs.
    fn excess_share(&self, solved: &Solved, way: usize) -> f64 {
        match solved.taken[way] > SOME || solved.excess[way] <= 0. {
            true => 0.,
            false => solved.excess[way] / self.costs[way].max(f64::MIN_POSITIVE),
        }
    }

    /// The best whole ways. They are looked for among some; the others can be part of a better
    /// choice only if they are worse by less than this one is than the best of parts of ways.
    fn best(&mut self, known: &[f64]) -> Option<Solved> {
        let all: Vec<usize> = (0..self.ways.len()).collect();
        let parts = self.solve(&all, false, None)?;
        let shares = all.iter().map(|&way| self.excess_share(&parts, way));
        let shares: Vec<f64> = shares.collect();
        let among = |known: &[f64], room: f64, share: f64| -> Vec<usize> {
            let may = |way: usize| parts.excess[way] <= room && shares[way] <= share;
            let ways = all.iter().copied();
            ways.filter(|&way| known[way] > SOME || may(way)).collect()
        };
        let mut some = among(known, f64::INFINITY, SHARES[0]);
        let mut found = self.without_circles(&some, known)?;
        for share in &SHARES[1..] {
            let room = found.cost * (1. - WORTH_MORE) - parts.cost;
            let next = among(&found.taken, room, *share);
            if next.len() > MOST_AT_ONCE {
                break;
            }
            if next.iter().any(|way| some.binary_search(way).is_err()) {
                some = next;
                found = self.without_circles(&some, &found.taken)?;
            }
        }
        Some(found)
    }

    /// The best whole ways among some, none of which wait for each other.
    fn without_circles(&mut self, among: &[usize], known: &[f64]) -> Option<Solved> {
        loop {
            let found = self.solve(among, true, Some(known))?;
            let circles = circles_of(self.ways, &found.whole());
            if circles.is_empty() {
                return Some(found);
            }
            self.circles.extend(circles);
        }
    }

    /// The best choice among some ways, of whole ones or of parts of them.
    ///
    /// * `known`: by way whether it is in a choice to start from, if there is one.
    fn solve(&self, among: &[usize], whole: bool, known: Option<&[f64]>) -> Option<Solved> {
        if self.budget.0.get() <= 0. {
            return None;
        }
        let largest = among.iter().map(|&way| self.costs[way]).fold(0., f64::max);
        let scale = if largest > 0. {
            LARGEST_COST / largest
        } else {
            1.
        };
        let mut problem = RowProblem::default();
        let costs = among.iter().map(|&way| self.costs[way] * scale);
        let columns: Vec<Col> = costs
            .map(|cost| problem.add_column_with_integrality(cost, 0.0..=1.0, whole))
            .collect();
        let copied = self.add_rows(&mut problem, among, &columns, whole);
        let size: usize = among.iter().map(|&way| self.ways[way].size()).sum();
        let mut model = problem.optimise(Sense::Minimise);
        model.set_option("mip_rel_gap", WORTH_MORE);
        model.set_option("mip_abs_gap", 0.);
        model.set_option("threads", 1);
        model.set_option("mip_max_nodes", (MOST_CASES / size.max(1)).max(1) as i32);
        // It takes longer than the solution.
        model.set_option("presolve", "off");
        if let Some(known) = known {
            let taken = |way: usize| known[way].round();
            let copies = |way: usize, op: OpId| {
                self.ways[way]
                    .copies
                    .iter()
                    .any(|&(copied, _)| copied == op)
            };
            let is_copied = |&op: &OpId| {
                let is_copied = among.iter().any(|&way| taken(way) > 0. && copies(way, op));
                f64::from(u8::from(is_copied))
            };
            let start = among.iter().map(|&way| taken(way));
            let start: Vec<f64> = start.chain(copied.iter().map(is_copied)).collect();
            model.set_solution(Some(&start), None, None, None);
        }
        let solved = model.try_solve().ok()?;
        let counted = solved.simplex_iteration_count() as f64;
        let steps = match whole {
            true => counted + STEPS_BESIDE,
            false => counted * PARTS_STEP,
        };
        self.budget.0.set(self.budget.0.get() - steps * size as f64);
        if solved.primal_solution_status() != HighsSolutionStatus::Feasible {
            return None;
        }
        let solution = solved.get_solution();
        let (mut taken, mut excess) = (vec![0.; self.ways.len()], vec![0.; self.ways.len()]);
        for (nth, &way) in among.iter().enumerate() {
            taken[way] = solution.columns()[nth];
            excess[way] = solution.dual_columns()[nth] / scale;
        }
        let costs = taken.iter().zip(&self.costs);
        let cost = costs.map(|(taken, cost)| taken * cost).sum();
        Some(Solved {
            cost,
            taken,
            excess,
        })
    }

    /// What makes a choice a program. Gives the ops that have a column too, behind those of the
    /// ways: whether an op is copied.
    fn add_rows(
        &self,
        problem: &mut RowProblem,
        among: &[usize],
        columns: &[Col],
        whole: bool,
    ) -> Vec<OpId> {
        let mut computed: BTreeMap<OpId, Vec<(Col, f64)>> = BTreeMap::new();
        let mut copied: BTreeMap<(OpId, OpId), Vec<(Col, f64)>> = BTreeMap::new();
        let mut given: BTreeMap<Given, BTreeSet<usize>> = BTreeMap::new();
        let mut read: BTreeMap<(Given, OpId), BTreeSet<usize>> = BTreeMap::new();
        for (nth, &way) in among.iter().enumerate() {
            let way = &self.ways[way];
            for &op in &way.computes {
                computed.entry(op).or_default().push((columns[nth], 1.));
            }
            for &copy in &way.copies {
                copied.entry(copy).or_default().push((columns[nth], 1.));
            }
            for &value in &way.gives {
                given.entry(value).or_default().insert(nth);
            }
            for &reader in &way.reads {
                read.entry(reader).or_default().insert(nth);
            }
        }
        // If one is copied, no way computes it for others, and all do that read it.
        let copies: BTreeSet<OpId> = copied.keys().map(|&(op, _)| op).collect();
        let copies = copies.into_iter().map(|op| {
            let column = problem.add_column_with_integrality(0., 0.0..=1.0, whole);
            (op, column)
        });
        let copies: BTreeMap<OpId, Col> = copies.collect();
        for (&op, &column) in &copies {
            computed.entry(op).or_default().push((column, 1.));
        }
        for row in computed.into_values() {
            problem.add_row(1.0..=1.0, row);
        }
        for ((op, _), mut row) in copied {
            row.push((copies[&op], -1.));
            problem.add_row(..=0., row);
        }
        let none = BTreeSet::new();
        for ((value, _), readers) in read {
            // One that gives the value too needs no other.
            let gives = given.get(&value).unwrap_or(&none);
            let needs = readers.difference(gives).map(|&nth| (columns[nth], 1.));
            let gives = gives.difference(&readers).map(|&nth| (columns[nth], -1.));
            problem.add_row(..=0., needs.chain(gives).collect::<Vec<_>>());
        }
        for circle in &self.circles {
            let steps = among
                .iter()
                .map(|&way| steps_in(circle, &self.ways[way]) as f64);
            let row = columns
                .iter()
                .copied()
                .zip(steps)
                .filter(|&(_, steps)| steps > 0.);
            problem.add_row(..=circle.len() as f64 - 1., row.collect::<Vec<_>>());
        }
        copies.into_keys().collect()
    }
}

/// The circles in which chosen ways wait for each other.
fn circles_of(ways: &[Way], chosen: &[usize]) -> Vec<Circle> {
    let mut waiting: HashMap<Link, Vec<usize>> = HashMap::new();
    for &way in chosen {
        for link in ways[way].waits() {
            waiting.entry(link).or_default().push(way);
        }
    }
    let behind = |way: usize| -> Vec<(Link, usize)> {
        let links = ways[way].holds_up();
        let next = |link| {
            waiting
                .get(&link)
                .into_iter()
                .flatten()
                .map(move |&next| (link, next))
        };
        links.flat_map(next).collect()
    };
    let mut found = vec![];
    let mut done = HashSet::new();
    for &start in chosen {
        // The ways up to this one, each with those behind it that are not looked at yet, and
        // the links between them.
        let mut path = vec![(start, behind(start))];
        let mut links = vec![];
        while let Some((way, open)) = path.last_mut() {
            let Some((link, next)) = open.pop() else {
                done.insert(*way);
                path.pop();
                links.pop();
                continue;
            };
            if let Some(from) = path.iter().position(|&(way, _)| way == next) {
                found.push([&links[from..], &[link]].concat());
            } else if !done.contains(&next) {
                path.push((next, behind(next)));
                links.push(link);
            }
        }
    }
    found
}

/// How many steps of a circle a way can be: it waits for the link ahead and holds up the next.
fn steps_in(circle: &[Link], way: &Way) -> usize {
    let ahead = circle.iter().cycle().skip(circle.len() - 1);
    let steps = ahead.zip(circle);
    let steps = steps.filter(|(ahead, next)| {
        way.holds_up().any(|link| link == **next) && way.waits().any(|link| link == **ahead)
    });
    steps.count()
}
