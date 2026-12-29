//! PDE problem specification, exact cell-averaged terminal payoffs, barrier parity
//! decomposition, and reusable `ReverseConvertible` embedded-put expansion helpers.

use crate::{
    instrument::{BarrierMonitoring, BarrierOption, Instrument, OptionType, RebateTiming},
    market::YieldCurve,
    pde::solver::eval_rebate_pv,
};

#[derive(Clone, Copy)]
pub(super) enum TerminalPayoff {
    Vanilla(OptionType, f64),
    Digital(OptionType, f64),
    /// `vanilla(S) - rebate`, used as the Out-leg terminal payoff in Knock-In parity.
    VanillaMinusRebate(OptionType, f64, f64),
}

impl TerminalPayoff {
    #[inline]
    pub(super) fn point_value(self, s: f64) -> f64 {
        match self {
            Self::Vanilla(OptionType::Call, k) => (s - k).max(0.0),
            Self::Vanilla(OptionType::Put, k) => (k - s).max(0.0),
            Self::Digital(OptionType::Call, k) => {
                if s > k {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Digital(OptionType::Put, k) => {
                if s < k {
                    1.0
                } else {
                    0.0
                }
            }
            Self::VanillaMinusRebate(ot, k, r) => Self::Vanilla(ot, k).point_value(s) - r,
        }
    }

    /// Exact average of the payoff over `[a, b]` to eliminate sub-grid kink/jump error.
    #[inline]
    pub(super) fn cell_average(self, a: f64, b: f64) -> f64 {
        let w = b - a;
        if w <= 0.0 {
            return self.point_value(a);
        }
        match self {
            Self::Vanilla(OptionType::Call, k) => {
                if b <= k {
                    0.0
                } else if a >= k {
                    f64::midpoint(a, b) - k
                } else {
                    let excess = b - k;
                    0.5 * excess * excess / w
                }
            }
            Self::Vanilla(OptionType::Put, k) => {
                if a >= k {
                    0.0
                } else if b <= k {
                    k - f64::midpoint(a, b)
                } else {
                    let excess = k - a;
                    0.5 * excess * excess / w
                }
            }
            Self::Digital(OptionType::Call, k) => {
                if b <= k {
                    0.0
                } else if a >= k {
                    1.0
                } else {
                    (b - k) / w
                }
            }
            Self::Digital(OptionType::Put, k) => {
                if a >= k {
                    0.0
                } else if b <= k {
                    1.0
                } else {
                    (k - a) / w
                }
            }
            Self::VanillaMinusRebate(ot, k, r) => Self::Vanilla(ot, k).cell_average(a, b) - r,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum BoundaryCondition {
    /// Zero-spot absorbing boundary: `dV/dt - r * V = 0`.
    AbsorbingZero,
    /// Far-field linearity boundary: `d^2V/dS^2 = 0`.
    LinearityFarField,
    /// Dirichlet knock-out boundary paying `rebate` with `timing`.
    DirichletRebate { rebate: f64, timing: RebateTiming },
}

#[derive(Clone, Copy)]
pub(super) struct ActiveBarrier {
    pub(super) barrier: f64,
    pub(super) is_down: bool,
    pub(super) is_continuous: bool,
    pub(super) monitored_at_expiry: bool,
    pub(super) rebate: f64,
    pub(super) timing: RebateTiming,
}

impl ActiveBarrier {
    #[inline]
    pub(super) fn rebate_pv(self, t: f64, maturity: f64, discount_curve: &YieldCurve) -> f64 {
        eval_rebate_pv(self.rebate, self.timing, t, maturity, discount_curve)
    }

    #[inline]
    pub(super) fn rebate_theta(self, t: f64, maturity: f64, discount_curve: &YieldCurve) -> f64 {
        if self.rebate == 0.0 {
            return 0.0;
        }
        match self.timing {
            RebateTiming::AtHit => 0.0,
            RebateTiming::AtExpiry => {
                discount_curve.forward_rate_raw(t) * self.rebate_pv(t, maturity, discount_curve)
            }
        }
    }

    #[inline]
    pub(super) fn is_knocked(self, spot: f64) -> bool {
        if self.is_down {
            spot <= self.barrier
        } else {
            spot >= self.barrier
        }
    }
}

/// Core specification for a single continuous/discrete PDE backward solve.
pub(super) struct PdeProblem<'a> {
    pub(super) payoff: TerminalPayoff,
    pub(super) maturity: f64,
    pub(super) left_bc: BoundaryCondition,
    pub(super) right_bc: BoundaryCondition,
    pub(super) barrier: Option<ActiveBarrier>,
    pub(super) discrete_obs_times: &'a [f64],
}

/// Decomposition of a [`BarrierOption`] into either one Knock-Out PDE or two Knock-In parity PDEs.
pub(super) enum BarrierProblems<'a> {
    KnockOut(PdeProblem<'a>),
    KnockIn {
        vanilla: PdeProblem<'static>,
        out_adj: PdeProblem<'a>,
    },
}

#[inline]
pub(super) fn plain_problem(payoff: TerminalPayoff, maturity: f64) -> PdeProblem<'static> {
    PdeProblem {
        payoff,
        maturity,
        left_bc: BoundaryCondition::AbsorbingZero,
        right_bc: BoundaryCondition::LinearityFarField,
        barrier: None,
        discrete_obs_times: &[],
    }
}

fn barrier_boundary_conditions(
    is_continuous: bool,
    is_down: bool,
    rebate: f64,
    timing: RebateTiming,
) -> (BoundaryCondition, BoundaryCondition) {
    if !is_continuous {
        return (
            BoundaryCondition::AbsorbingZero,
            BoundaryCondition::LinearityFarField,
        );
    }
    let dirichlet = BoundaryCondition::DirichletRebate { rebate, timing };
    if is_down {
        (dirichlet, BoundaryCondition::LinearityFarField)
    } else {
        (BoundaryCondition::AbsorbingZero, dirichlet)
    }
}

pub(super) fn barrier_problems(bar: &BarrierOption) -> BarrierProblems<'_> {
    let mat = bar.maturity().years();
    let k = bar.strike().value();
    let b = bar.barrier().value();
    let rebate = bar.rebate().value();
    let obs_times: &[f64] = match bar.monitoring() {
        BarrierMonitoring::Continuous => &[],
        BarrierMonitoring::Discrete(sched) => sched.as_slice(),
    };
    let is_continuous = obs_times.is_empty();
    let monitored_at_expiry = bar.is_monitored_at_expiry();
    let is_down = bar.barrier_kind().is_down();

    if bar.barrier_kind().is_knock_out() {
        let (left_bc, right_bc) =
            barrier_boundary_conditions(is_continuous, is_down, rebate, bar.rebate_timing());
        BarrierProblems::KnockOut(PdeProblem {
            payoff: TerminalPayoff::Vanilla(bar.option_type(), k),
            maturity: mat,
            left_bc,
            right_bc,
            barrier: Some(ActiveBarrier {
                barrier: b,
                is_down,
                is_continuous,
                monitored_at_expiry,
                rebate,
                timing: bar.rebate_timing(),
            }),
            discrete_obs_times: obs_times,
        })
    } else {
        let (left_bc, right_bc) =
            barrier_boundary_conditions(is_continuous, is_down, 0.0, RebateTiming::AtExpiry);
        BarrierProblems::KnockIn {
            vanilla: plain_problem(TerminalPayoff::Vanilla(bar.option_type(), k), mat),
            out_adj: PdeProblem {
                payoff: TerminalPayoff::VanillaMinusRebate(bar.option_type(), k, rebate),
                maturity: mat,
                left_bc,
                right_bc,
                barrier: Some(ActiveBarrier {
                    barrier: b,
                    is_down,
                    is_continuous,
                    monitored_at_expiry,
                    rebate: 0.0,
                    timing: RebateTiming::AtExpiry,
                }),
                discrete_obs_times: obs_times,
            },
        }
    }
}

pub(super) struct ExpandedProblem<'a> {
    pub(super) problem: PdeProblem<'a>,
    pub(super) strike: f64,
    pub(super) scale: f64,
}

pub(super) fn expand_instrument_problems<'a>(
    inst: &'a Instrument,
    qty: f64,
    out: &mut Vec<ExpandedProblem<'a>>,
) {
    match inst {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            out.push(ExpandedProblem {
                problem: plain_problem(
                    TerminalPayoff::Vanilla(*option_type, strike.value()),
                    maturity.years(),
                ),
                strike: strike.value(),
                scale: qty,
            });
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            out.push(ExpandedProblem {
                problem: plain_problem(
                    TerminalPayoff::Digital(*option_type, strike.value()),
                    maturity.years(),
                ),
                strike: strike.value(),
                scale: qty,
            });
        }
        Instrument::Barrier(bar) => {
            let k = bar.strike().value();
            match barrier_problems(bar) {
                BarrierProblems::KnockOut(problem) => {
                    out.push(ExpandedProblem {
                        problem,
                        strike: k,
                        scale: qty,
                    });
                }
                BarrierProblems::KnockIn { vanilla, out_adj } => {
                    out.push(ExpandedProblem {
                        problem: vanilla,
                        strike: k,
                        scale: qty,
                    });
                    out.push(ExpandedProblem {
                        problem: out_adj,
                        strike: k,
                        scale: -qty,
                    });
                }
            }
        }
        Instrument::ReverseConvertible(_) => {
            // Callers pre-expand ReverseConvertible into its embedded put plus deterministic bond.
        }
    }
}

/// Materializes embedded puts for `ReverseConvertible` instruments so all expanded
/// [`PdeProblem`] values share a single borrow lifetime across flat parallel batches.
pub(super) struct RcPutArena {
    rc_puts: Vec<(Instrument, f64)>,
    entries: Vec<(usize, bool, f64)>,
}

impl RcPutArena {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            rc_puts: Vec::new(),
            entries: Vec::with_capacity(cap),
        }
    }

    pub(super) fn push(&mut self, orig_idx: usize, inst: &Instrument, qty: f64) {
        match inst {
            Instrument::ReverseConvertible(rc) => {
                self.rc_puts
                    .push((rc.embedded_put(), -qty * rc.put_ratio()));
                self.entries.push((self.rc_puts.len() - 1, true, 0.0));
            }
            Instrument::Vanilla { .. } | Instrument::Digital { .. } | Instrument::Barrier(_) => {
                self.entries.push((orig_idx, false, qty));
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn expand_with<'a, F>(&'a self, get_inst: F) -> Vec<ExpandedProblem<'a>>
    where
        F: Fn(usize) -> &'a Instrument,
    {
        let mut raw_problems = Vec::with_capacity(self.entries.len() + 2);
        for &(idx, is_rc, qty) in &self.entries {
            if is_rc {
                let (ref put_inst, put_qty) = self.rc_puts[idx];
                expand_instrument_problems(put_inst, put_qty, &mut raw_problems);
            } else {
                expand_instrument_problems(get_inst(idx), qty, &mut raw_problems);
            }
        }
        raw_problems
    }
}
