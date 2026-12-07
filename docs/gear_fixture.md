# Gear fixture

`mjfit.gear_fixture(...)` and `mjfit gear_fixture` create a square fixture,
one or two hinged anchor gears, their shafts, and a free gear on its shaft.
The fixture has no floor. The free gear is `gear_b`; the anchors are `gear_a`
and optionally `gear_c`. In a three-gear fixture the free shaft lies on the
anchors' common outer tangent. Set `motor=True` or `--motor` to add a debug
actuator on `gear_a`; anchors are passive by default.

```bash
mjfit gear_fixture --teeth 16 20 24 --module 0.00275 \
  --pressure-angle 22.5 --tooth-width 0.46 --face-width 0.0115 \
  --backlash 0.0005 0.0005 --bore-clearance 0.00075 \
  --shaft-radius 0.005 --shaft-stickout 0.0065 --free-mass 0.202 \
  --fixture-friction 0.5 --shaft-friction 0.5 --anchor-friction 0.4 \
  --contact-time 0.005 --damping 0.0032 --hinge-frictionloss 0.001 \
  --motor -o fixture.xml
```

Lengths are meters and mass is kilograms. Supply two tooth counts for one
anchor or three for two; backlash accepts one value or one per anchor. The
backlash is a nominal tangential gap at the operating pitch circle; polygonal
flanks can shift measured contact play. The fixed 18 mm boss protrusion, bore
resolution, tangent arrangement, plate dimensions, collision representation,
and debug motor strength are construction choices rather than sampled options.
Three points approximate contact between the free gear and plate; the disc and
boss do not otherwise collide with the plate. Robot and floor are not included.

Run `mjfit gear_fixture --help` for all arguments. Randomized study parameters
are sampled by the Playground task, not by this generator.
