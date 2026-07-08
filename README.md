# Crystal Energy Prediction using Graph Neural Networks

A Message Passing Neural Network (MPNN) pipeline that predicts DFT total energies of transition metal-substituted cubic ZrO₂ crystal structures directly from atomic structure, as a fast surrogate for expensive Density Functional Theory (DFT) calculations.

## Overview

Density Functional Theory (DFT) is the standard method for computing the total energy of crystalline materials, but it is computationally expensive — especially when many candidate compositions need to be screened. This project builds a Graph Neural Network (GNN) that learns the mapping between crystal structure and DFT total energy, offering a much faster alternative for high-throughput screening.

Starting from the cubic fluorite structure of zirconia (ZrO₂) as a structural template, the Zr cation sublattice was systematically substituted with 40 different metallic elements (alkali, alkaline-earth, transition, and post-transition metals), producing 160 unique M₄O₈ crystal structures. Each structure was relaxed and its DFT total energy computed using Quantum ESPRESSO (via the Burai GUI). An MPNN was then trained to predict these DFT energies directly from the atomic structure, without running DFT itself.

## Key Results

| Model | Test MAE | Test R² |
|---|---|---|
| Baseline (GCNConv, inverse-distance edges) | 54.16 eV | 0.789 |
| **Final (CGCNN-style, Gaussian RBF edges)** | **22.18 eV** | **0.974** |

The final model uses Gaussian-smeared (radial basis function) edge features and Crystal Graph Convolution (CGConv) layers with batch normalization and residual connections, cutting test error by more than half compared to the baseline.

## Dataset

- **160 crystal structures**, general formula M₄O₈ (4 metal + 8 oxygen atoms per cell)
- Base scaffold: cubic ZrO₂ (fluorite structure)
- 40 substituent metals, including:
  - Alkali / alkaline-earth: Ba, Ca, Sr, Mg, Be
  - Transition metals: Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Nb, Mo, Tc, Ru, Rh, Pd, Ag, Hf, Ta, W, Re, Os, Ir, Pt, Au
  - Post-transition / metalloids: Al, Ga, In, Tl, Sn, Pb, B, Si, Ge, Cd
  - Several mixed-metal sublattices (e.g. Ti/Hf, Zr/Ag)
- Structural inputs: Quantum ESPRESSO `.geom.in` files (lattice parameter, atomic species, Cartesian coordinates)
- Labels: DFT-relaxed total energy (eV) and per-atom energy, stored in `labels.csv`

## Repository Structure

```
├── Crystal_energy.ipynb        # Main notebook: data parsing, graph construction, model training & evaluation
├── Project/
│   ├── labels.csv               # DFT total/per-atom energies for all 160 structures
│   └── Geom.in Files/            # Quantum ESPRESSO .geom.in structural input files
├── best_cgcnn_model.pt          # Saved checkpoint of the best-performing CGCNN-style model
└── README.md
```

## Method

1. **Parsing**: A regex-based parser reads each `.geom.in` file and extracts element symbols and Cartesian coordinates.
2. **Node features** (invariant, per atom): atomic number, atomic mass, Pauling electronegativity, atomic radius, valence electron count — retrieved via the `mendeleev` package.
3. **Graph construction**: atoms within a 6 Å cutoff radius are connected by an edge.
4. **Edge features**:
   - Baseline model: inverse interatomic distance (1/d)
   - Final model: Gaussian-smeared radial basis function (RBF) expansion of distance (50 dimensions, 0–6 Å)
5. **Architecture**:
   - Baseline: 3× `GCNConv` layers with residual connections
   - Final: 3× `CGConv` (Crystal Graph Convolution) layers with batch normalization and residual connections
6. **Readout**: sum pooling over atoms (energy is an extensive property) → feed-forward regression head → predicted total energy
7. **Training**: AdamW optimizer, MSE loss, standardized features/targets, 85/15 train/test split
   - Baseline: 200 epochs, lr = 0.002
   - Final model: 300 epochs, lr = 0.003, with `ReduceLROnPlateau` scheduler and best-checkpoint saving

## Tools & Libraries

- Python, PyTorch, PyTorch Geometric (PyG)
- `mendeleev` (elemental descriptors)
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`
- Quantum ESPRESSO / Burai (DFT structure generation and relaxation)

## How to Run

1. Install dependencies:
   ```bash
   pip install torch torch_geometric mendeleev pandas numpy scikit-learn matplotlib
   ```
2. Open `Crystal_energy.ipynb` in Jupyter.
3. Update the base directory path to point to the `Project/` folder containing `labels.csv` and `Geom.in Files/`.
4. Run all cells to parse the data, build graphs, train both models, and reproduce the evaluation plots (loss curves, parity plot, feature importance).

## Extensions & Applications

- **Extension**: the same graph/MPNN framework can be extended to predict electronic band gap as an additional target, using the same crystal-graph representation.
- **Application**: the trained model can be used to pre-screen large numbers of candidate metal substitutions, narrowing them down to a small promising subset before committing computational resources to full DFT optimization — reducing the overall cost of the materials-discovery pipeline.

## Authors

- Banda Karthik
- Dupakuntla Satvik

## References

1. Xie, T., & Grossman, J. C. (2018). Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Physical Review Letters*, 120(14), 145301.
2. Schleder, G. R., Padilha, A. C. M., Acosta, C. M., Costa, M., & Fazzio, A. (2019). From DFT to machine learning: recent approaches to materials science — a review. *J. Phys. Mater.*, 2(032001).
3. Bechtel, T., Speckhard, D. T., Godwin, J., & Draxl, C. (2025). Band-Gap Regression with Architecture-Optimized Message-Passing Neural Networks. *Chemistry of Materials*, 37, 1358–1369.