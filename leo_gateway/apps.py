"""core.App wrappers so gateway autonomy runs under the shared onboard brain."""
from __future__ import annotations
from core.app import App, Cost
from . import maneuver as mv


class ConjunctionApp(App):
    """Plans avoidance for incoming warnings; executes burn only if platform budgets allow."""
    name = "conj_mgr"
    priority = 9
    essential = True            # collision avoidance survives SAFE mode
    degradable = False

    def __init__(self, sat_rec, deb_recs, period_s=60.0, pc_limit=1e-6):
        super().__init__()
        self.sat_rec, self.deb_recs, self.period_s, self.pc_limit = sat_rec, deb_recs, period_s, pc_limit
        self.warnings: list = []         # Conjunction objects from the screening service
        self.plans: dict = {}
        self.executed: list = []
        self.blocked: list = []

    def cost(self):
        return Cost(2.0, 150 if any(id(w) not in self.plans for w in self.warnings) else 5)

    def step(self, ctx):
        for w in self.warnings:
            if id(w) not in self.plans and w.pc > self.pc_limit and w.tca > ctx.t:
                plan = mv.plan_avoidance(self.sat_rec, self.deb_recs[w.deb], w.tca, now=ctx.t, pc_limit=self.pc_limit)
                self.plans[id(w)] = plan
                ctx.bus.publish("maneuver.plan", (w, plan))
                ctx.telemetry.event(ctx.t, "maneuver_planned", dv=round(plan.dv_mps, 3), pc_before=w.pc, pc_after=plan.new_pc)
        for w in self.warnings:
            plan = self.plans.get(id(w))
            if plan and plan.feasible and plan.dv_mps > 0 and id(plan) not in [id(p) for p, _ in self.executed] \
                    and ctx.t >= plan.t_burn:
                if mv.burn_feasible(ctx.budgets, plan):
                    ctx.budgets.commit(35.0, 200.0, 0)
                    self.executed.append((plan, ctx.t))
                    ctx.telemetry.event(ctx.t, "burn_executed", dv=round(plan.dv_mps, 3))
                else:
                    self.blocked.append((plan, ctx.t))
                    ctx.telemetry.event(ctx.t, "burn_blocked_by_budget")


class RoutingApp(App):
    """Onboard routing manager: recomputes next-hop tables when a link/neighbour fails."""
    name = "router"
    priority = 8
    essential = True
    degradable = False

    def __init__(self, period_s=5.0):
        super().__init__()
        self.period_s = period_s
        self.recomputes = 0
        self._dirty = False

    def cost(self):
        return Cost(1.5, 120 if self._dirty else 15)

    def on_fault(self, fault):
        if fault.kind in ("link_loss", "node_loss"):
            self._dirty = True

    def step(self, ctx):
        if self._dirty:
            self.recomputes += 1
            self._dirty = False
            ctx.telemetry.event(ctx.t, "reroute")
