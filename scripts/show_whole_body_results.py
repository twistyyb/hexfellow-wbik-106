import json, sys
for f in sys.argv[1:]:
    print('##', f)
    for r in json.load(open(f)):
        g = lambda k: r.get(k, float('nan'))
        print(f"{r['profile'][-12:]:12} {r['scenario']:22} {g('ticks')}/{g('planned_ticks')} pk {g('peak_err_mm'):7.1f} rms {g('rms_err_mm'):6.1f} fin {g('final_err_mm'):6.2f} rot {g('peak_rot_deg'):5.1f} base {g('base_path_m'):5.2f} v {g('peak_base_v'):4.2f} lift {g('lift_range_mm'):6.1f} arm {g('arm_path_rad'):6.2f} ms {g('solve_ms_median'):3.1f}/{g('solve_ms_p99'):4.1f} stop={r.get('stop')} fault={(r.get('fault') or '')[:70]}")
