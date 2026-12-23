# Code for "Loss of memory in the dynamic Maxwell problem"

Charges in uniform motion, with c=1, positions uniform in the unit ball, velocities uniform in the ball of radius 0.9.
The C programs are compiled with

    gcc -O3 -march=native -ffast-math -o track track.c -lm

and the same for the others. The Python scripts need numpy and scipy.

| file | what it does | section |
|---|---|---|
| `slices.py N` | all the zeros on a random complex hyperplane of spacetime, for one large charge, N=3,4,5 | 2 |
| `velocity.py` | the mean velocity field V(x,t) and its flow, with a direct test on random triples of light cones | 3, 8 |
| `identities.py` | the formulas for the mean velocity and for the dispersion | 3 |
| `checks.py` | independent computation of V, of the dispersion, of the flow, of the Levy measure, and of the birth for 3 charges | 3, 5, 8, 9 |
| `velocitycheck.py` | the moments and the tail of the velocity of a common point of 3 light cones | 3 |
| `stable.py`, `field.py` | the size of the field at a complex point, and its characteristic function | 5 |
| `quadruples.py` | the exchanges for random quadruples of light cones: all the 216 solutions are connected | 6 |
| `cubic.py` | the exchange of 2 light cones on the cubic X^3+Y^3=1, with the test of the exact formula, and the critical values for different charges | 6 |
| `incidence.py` | the dimension of the set of the light cones which pass through 2 points, or are tangent to a direction | 7 |
| `flight.py` | the limiting process at a fixed point, and the averages of its velocity | 7 |
| `exchange.c` | one large charge: follows typical zeros, and tests at 4 times if they are still with their triple | 7 |
| `limit.py` | the limiting process for one large charge | 7 |
| `summary.py` | the integer counts behind the tables for one large charge, and a check of the table for the real equilibria | 7, 9 |
| `typical.c` | uniformly chosen zeros for comparable charges, or with one large charge, from time 0 to time 1 | 8 |
| `flow.c` | the solution of dx/dt=V(x,t) for the starting points in a file | 8 |
| `energy.py` | the mean of the squared velocity for uniformly chosen zeros and for common points | 8 |
| `errors.py`, `regress.py` | the tables with the distances to the flow | 8 |
| `track.c`, `clouds.py` | clouds of zeros which start close to one point | 8 |
| `common.py` | common points of 3 random light cones which start at one point | 8 |
| `tracking.py` | test of the continuation of the zeros, with 2 step sizes | 8 |
| `folds.c` | the births and deaths of real equilibria | 9 |
| `picture.py` | the first picture | introduction |

The folder `results` has the outputs, and the commands are in `results/commands.txt`. The outputs come from gcc 13.3.0, with the options
above, Python 3 and numpy 2, on a 64 bit Intel processor. The random simulations in C depend a little on the compiler,
because Newton's method decides which random numbers are used. With gcc 14.2.0 there are other samples, with the same statistics.
