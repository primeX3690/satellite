from demo.integrated_sat import run
from sar_edge.run import quick_pipeline


# verifies: REQ-SYS-01
def test_one_brain_three_missions_survives_power_loss_and_avoids_collision():
    pipe = quick_pipeline(n_train=6)
    core = run(False, pipe)
    naive = run(True, pipe)
    assert core["blackout_at_h"] is None and core["min_soc"] > 0.05
    assert core["avoidance_burn_executed"] and core["maneuver"]["pc_after"] <= 1e-6
    assert core["sar_scenes_processed"] > 10 and core["fdir_recoveries"] >= 1
    assert naive["blackout_at_h"] is not None and not naive["avoidance_burn_executed"]
