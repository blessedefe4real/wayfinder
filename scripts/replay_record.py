"""Record one v1.2 mission tick by tick for the replay video."""
import pickle, sys
import numpy as np
import wayfinder.mission as M
import wayfinder.interface as I

def record(seed, scenario, stack=M.WAYFINDER_V12):
    SIMS, LOG, CTRL = [], [], []
    oi = I.SimRobot.__post_init__
    def pi(self):
        oi(self); SIMS.append(self)
    I.SimRobot.__post_init__ = pi
    ostep = M.MissionController.step
    def step(self, obs):
        if not CTRL: CTRL.append(self)
        cmd = ostep(self, obs)
        p = self.est.pose
        kf = self.tracker.kf.x if self.phase == "track" else None
        LOG.append(dict(est=(p.x, p.y, p.th), phase=self.phase, k=self.k, lidar=None if obs.lidar is None else obs.lidar.astype(np.float32),
                        escapes=self.escapes, marks=self.stale_marks, reversing=self.reversing > 0,
                        bearing=None if kf is None else float(kf[0]), static=list(self.static_pts),
                        L=self.est.L[self.est.best].astype(np.float16).copy() if len(LOG) % 5 == 0 else None))
        return cmd
    M.MissionController.step = step
    try:
        perturb = {"hard": {}, "wheels": {"enc_scale": (0.997, 1.003), "scrub": 0.035},
                   "moved": M.STRESS_V6["Furniture moved 0.5 m (passable)"],
                   "all": M.STRESS_V6["All step-5 stresses, furniture passable"]}[scenario]
        r = M.run_mission(stack, seed, perturb=perturb)
    finally:
        I.SimRobot.__post_init__ = oi; M.MissionController.step = ostep
    sim, ctrl = SIMS[0], CTRL[0]
    g = ctrl.est.grid
    return dict(seed=seed, scenario=scenario, success=r.success, collided=r.collided, time=r.time, route_time=r.route_time,
                path=np.asarray(r.path), person=np.asarray(r.person_path), log=LOG,
                segments=np.asarray(sim.world.segments), circles=np.asarray(sim.world.circles),
                nodes=np.asarray(ctrl.nodes), grid=(g.x0, g.y0, g.res), err_n5=r.true_error_at_n5)

if __name__ == "__main__":
    seed, scen = int(sys.argv[1]), sys.argv[2]
    d = record(seed, scen)
    L = d["log"]
    print(seed, scen, "success", d["success"], "time", d["time"], "ticks", len(L), "escapes", L[-1]["escapes"], "marks", L[-1]["marks"], "n5err", d["err_n5"])
    if len(sys.argv) > 3: pickle.dump(d, open(sys.argv[3], "wb"))
