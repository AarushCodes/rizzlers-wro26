# D4 - Design-justification table (Meaningful Engineering)

| Choice | Why (one-line justification) |
|---|---|
| Compliant pinch gripper  (not suction) | Positive mechanical hold on a 12 mm fragment via its preserved flat grip edge; TPU pads absorb vision error; nothing to bleed, no drop in transit. |
| Cartesian moving-gantry  (not a robot arm) | A fixed overhead camera needs a fixed bed; lower backlash and far simpler to build, calibrate and debug than an articulated arm. |
| Servo Z-lift  (not stepper + leadscrew) | Drops a stepper, driver and leadscrew; inherently fail-safe up; the lever's small X-arc is calibrated out in vision. |
| 28BYJ-48 theta on its own bought bearing  (not the motor shaft) | Tiny, light head -> low inertia; backlash removed by a unidirectional final approach + vision; the motor costs ~$3. |
| Print-everything in PLA/TPU  (buy only motion-critical parts) | Only rails, wheels, bearings, motors and electronics are bought; everything else prints -> 'any temple can rebuild it from our files'. |
| Camera as the single primary sensor | One rich sensor confirms grasp, placement and theta by vision; no force/encoder sensors to add cost and failure modes - the value is the algorithm. |
| Dual power rails  (12 V steppers/logic + dedicated 5 V buck) | A separate servo/28BYJ rail prevents the brown-out freeze that kills shared-supply builds when a servo stalls. |
| Heat-set brass inserts at every structural joint | Metal threads in printed parts; no plastic is threaded directly, so joints survive repeated assembly and transport (visible in the exploded view). |
