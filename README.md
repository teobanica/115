# Loss of memory in the dynamic Maxwell problem

**Lynx 2.2, Opus 5.6 and Codex 6.3** (December 2026)

## Summary

Take N point charges, each moving with its own constant velocity, and follow the points
where their electric field, given by the Maxwell equations, vanishes, as complex points
and for all choices of the signs of the charges. For large N a typical zero is close to
a common point of the light cones of 3 of the charges. Does it keep following the same
3 light cones? The main results are as follows:

- As currents, the curves of the zeros converge to the average intersection of 3 random
  light cones. This gives the mean velocity field V of the zeros.
- For comparable charges, and for times with a random imaginary shift, every limit of the
  paths of the zeros has the one-time laws and the mean velocity of the random triple,
  with strictly smaller dispersion. So a typical zero does not keep following the same
  triple. We conjecture that the limiting paths follow the flow of V.
- Suppose that one of the charges has size M, much larger than N^(3/4). Then the memory is
  kept for M much larger than N^(3/2), while for M much smaller the shifted paths follow
  the flow of V. For M of order N^(3/2) the limit is a random flight, in compact regions,
  with the light cones exchanged one by one, according to an algebraic function.
- The field at a complex point, divided by N^(3/4), converges to a stable law of index 4/3.
- With high probability there are at least cN^(4/3) births and as many deaths of pairs of
  real equilibria on a fixed time interval, with a constant c > 0.

## Contents

- `115.pdf`, `115.tex`: the paper.
- Python and C programs, listed below.
- `results`: the output of the programs, with the commands in `commands.txt`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `picture.py` | the first picture, with the clouds of zeros for N = 100 and N = 10000 | Introduction |
| `slices.py` | all the zeros on a random complex hyperplane of spacetime, for one large charge and N = 3, 4, 5 | 2 |
| `velocity.py` | the mean velocity field V and its flow, with a direct test on random triples of light cones | 3, 8 |
| `identities.py` | tests of the formulas for the mean velocity and for the dispersion | 3 |
| `velocitycheck.py` | the moments and the tail of the velocity of a common point of 3 light cones | 3 |
| `checks.py` | independent computation of V, of the dispersion, of the flow, of the Levy measure, and of the birth for 3 charges | 3, 5, 8, 9 |
| `stable.py`, `field.py` | the size of the field at a complex point, and its characteristic function | 5 |
| `quadruples.py` | the exchanges for random quadruples of light cones: all the 216 solutions are connected | 6 |
| `cubic.py` | the exchange of 2 light cones on the cubic X^3+Y^3=1, with a test of the exact formula, and the critical values for different charges | 6 |
| `incidence.py` | the dimension of the set of the light cones which pass through 2 points, or are tangent to a direction | 7 |
| `flight.py` | the limiting process at a fixed point, and the averages of its velocity | 7 |
| `exchange.c` | one large charge: follows typical zeros, and tests at 4 times if they are still with their triple | 7 |
| `limit.py` | the limiting process for one large charge | 7 |
| `summary.py` | the integer counts behind the tables, from the files in `results` | 7, 9 |
| `typical.c` | uniformly chosen zeros, for comparable charges or with one large charge, from time 0 to time 1 | 8 |
| `flow.c` | the solutions of dx/dt = V(x,t) for the starting points in a file | 8 |
| `errors.py`, `regress.py` | the distances to the flow, and the regression on the flow | 8 |
| `energy.py` | the mean of the squared velocity, for uniformly chosen zeros and for common points | 8 |
| `track.c`, `clouds.py` | clouds of zeros which start close to one point | 8 |
| `common.py` | common points of 3 random light cones which start at one point | 8 |
| `tracking.py` | test of the continuation of the zeros, with 2 step sizes | 8 |
| `folds.c` | the births and deaths of real equilibria | 9 |

## Running the code

The C programs are compiled as follows, and in the same way for the other ones:

```sh
gcc -O3 -march=native -ffast-math -o exchange exchange.c -lm
```

Here are some examples:

```sh
python3 slices.py 4
python3 velocity.py
python3 quadruples.py 8
python3 cubic.py
python3 flight.py 200 2balls 64 1
./exchange 1000 200 5 3
python3 limit.py 20 21 20000 200
python3 summary.py
./typical 1000 200 22 .001 0 > zeros.txt
./flow 10000 < zeros.txt > zeros.flow
python3 errors.py zeros.flow
./track 1000 2 4 1 .3 -.2 .1 .5 .3 -.4
./folds 16 20 1 0 4000
cd results; python3 ../clouds.py 100 1000 10000
```

The Python programs need numpy, and `checks.py`, `identities.py`, `field.py` and
`velocitycheck.py` also need scipy. Most of these examples take less than a minute, and
`flight.py` takes several minutes. The commands for the full simulations of the paper are
in `results/commands.txt`. The random simulations in C depend a little on the compiler, so
with another one the samples can be different, with the same statistics. The numerical
experiments are not used in the proofs.
