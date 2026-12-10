"""Close on an object by tip-force feedback instead of to a fixed opening (needs grip mode's calibrated forces).

Streams the target opening once per driver loop: at the speed cap to `approach_deg`, then creeping closed at
`creep_dps`, never more than LEAD_DEG inside the measured jaw, until grip mode feels the object. From there the
target sits `depth` inside the jaw where the pads first touched, and an integral on the mean tip force moves the depth
to hold `force_n`, so the squeeze no longer depends on knowing the object's width. Reaching `floor_deg` without
contact is a miss and the target stays there. Grip mode's own force cap and fault stay on as the backstop; run it
with `grip_squeeze=False` so the policy's squeeze table doesn't add to the depth.

Example: a rigid tube at 13.3 deg, approach 20, 3 N: closes to 20 at speed, creeps to 13.3, holds about 3 N.
"""
LEAD_DEG = 0.5
KI_DEG_PER_N_S = 0.5
DEPTH_MAX_DEG = 4.0


class ForceClose:
    def __init__(self, gripper, approach_deg: float, floor_deg: float, force_n: float, creep_dps: float = 5.0):
        self.g, self.floor, self.force_n, self.creep = gripper, floor_deg, force_n, creep_dps
        self.approach = self.target = max(approach_deg, floor_deg)
        self.contact_jaw, self.depth, self.last = None, 0.0, None

    @property
    def missed(self) -> bool:
        return self.contact_jaw is None and self.target <= self.floor

    def step(self, now: float) -> float:
        dt = 0.0 if self.last is None else now - self.last
        self.last = now
        measured = self.g.measured_jaw()
        if measured is None:
            return self.target
        jaw, grip = measured[0], self.g.grip
        if self.contact_jaw is None and grip.contact:
            self.contact_jaw, self.depth = jaw, min(LEAD_DEG, max(0.0, jaw - self.target))
        if self.contact_jaw is None:
            if jaw <= self.approach + LEAD_DEG:
                self.target = max(self.floor, min(self.target - self.creep * dt, jaw - LEAD_DEG))
        elif grip.f is not None:
            self.depth = min(DEPTH_MAX_DEG, max(0.0, self.depth + KI_DEG_PER_N_S * (self.force_n - grip.f) * dt))
            self.target = max(self.floor, self.contact_jaw - self.depth)
        return self.target
