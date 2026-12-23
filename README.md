# SOPPH

Python, C++, and Java implementations of SOPPH (Self-Organizing Prototypes with Cluster Extraction via Persistent Homology).

SOPPH is an online clustering algorithm. It learns the samples one at a time and represents the data by nodes.
The clusters are extracted from the nodes by persistent homology.
The numbers of nodes and clusters are determined from the data, and there is no parameter to set.
The constants and rules in the code are the values used in the paper.

## Folder structure

```
datasets/
  iris.csv                     Iris (class label in the last column)
  optdigits.csv                OptDigits (class label in the last column)
python/
  sopph.py                     SOPPH class
  sopph_metrics.py             evaluation metrics
  mainSOPPH.py                 evaluation on stationary and nonstationary streams
  mainSOPPH_heldout.py         evaluation of class-incremental learning on held-out test samples
  requirements.txt             required packages
cpp/
  sopph.hpp                    SOPPH class
  sopph_metrics.hpp            evaluation metrics
  main_sopph.cpp               evaluation on stationary and nonstationary streams
  main_sopph_heldout.cpp       evaluation of class-incremental learning on held-out test samples
  Makefile                     builds the two main programs
java/
  SOPPH.java                   SOPPH class
  SOPPHMetrics.java            evaluation metrics
  MainSOPPH.java               evaluation on stationary and nonstationary streams
  MainSOPPHHeldout.java        evaluation of class-incremental learning on held-out test samples
```

## Requirements

- Python: the packages in `python/requirements.txt`.
- C++: a compiler that supports C++17, and make. No other library is required.
- Java: JDK 11 or later. No other library is required.

```bash
pip install -r python/requirements.txt
```

## Usage

Python

```python
from sopph import SOPPH

model = SOPPH()
model.fit(X)              # X: array of shape (n_samples, n_features); rows are learned in order
labels = model.predict(X)
```

C++ (`X` is a `std::vector<std::vector<double>>`, with one inner vector per sample)

```cpp
#include "sopph.hpp"

SOPPH model;
model.fit(X);
std::vector<int> labels = model.predict(X);
```

Java (`X` is a `double[][]`, with one row per sample)

```java
SOPPH model = new SOPPH();
model.fit(X);
int[] labels = model.predict(X);
```

Further calls to `fit` continue learning from the current state. `predict` does not change the learned state. The cluster labels start at 0.
`predict` requires at least one node that represents two or more samples.

| Python | C++ | Java | Value |
| --- | --- | --- | --- |
| `n_nodes_` | `n_nodes()` | `getNumNodes()` | number of all nodes |
| `n_active_nodes_` | `n_active_nodes()` | `getNumActiveNodes()` | number of nodes with a cluster label, set by `predict` |
| `n_clusters_` | `n_clusters()` | `getNumClusters()` | number of clusters, set by `predict` |
| `nodes_` | `nodes()` | `getNodes()` | positions of the nodes |
| `support_` | `support()` | `getSupport()` | number of samples represented by each node |

## Examples

```bash
cd python
python mainSOPPH.py --setting both   # stationary and nonstationary streams of Iris, 30 trials
python mainSOPPH_heldout.py          # class-incremental learning on Iris with held-out test samples, 30 trials
```

- `mainSOPPH.py`: the clusters are evaluated on the samples used for learning. In the stationary setting, all samples are shuffled and learned once. In the nonstationary setting, the classes are given one at a time in a random order, and the model is evaluated after each class on all classes learned so far.
- `mainSOPPH_heldout.py`: each class is divided into training and test samples at a ratio of 8:2. The classes are learned one at a time, and the test samples of the classes learned so far are evaluated after each class. The script also prints the backward transfer (BWT).

Output of `mainSOPPH.py --setting both` (mean ± standard deviation over 30 trials):

| Dataset | Setting | Nodes | Clusters | ARI | AMI |
| --- | --- | --- | --- | --- | --- |
| Iris | Nonstationary | 20.8 ± 3.2 | 4.8 ± 1.1 | 0.669 ± 0.078 | 0.727 ± 0.050 |
| Iris | Stationary | 11.4 ± 2.7 | 3.1 ± 0.3 | 0.730 ± 0.082 | 0.771 ± 0.061 |
| OptDigits | Nonstationary | 179.7 ± 11.6 | 23.3 ± 1.3 | 0.694 ± 0.029 | 0.814 ± 0.010 |
| OptDigits | Stationary | 125.6 ± 7.0 | 17.5 ± 0.8 | 0.764 ± 0.030 | 0.831 ± 0.012 |

The main programs of all three versions read Iris from `datasets/iris.csv`. To use OptDigits, comment out the lines that set the Iris file and uncomment the lines that set `optdigits.csv`, near the top of each main program. The C++ and Java programs run the same evaluations as the Python scripts.

```bash
cd cpp
make
./main_sopph --setting both
./main_sopph_heldout
```

```bash
cd java
javac *.java
java MainSOPPH --setting both
java MainSOPPHHeldout
```

Given the samples in the same order, the Python, C++, and Java versions give the same results up to floating-point rounding. The C++ and Java programs shuffle the samples with their own random number generators, so their numbers differ from the table above.

## License

MIT License. See [LICENSE](LICENSE).
