# TLCRH, TSH, PTCI, TFDI, and TCRI Feature Extraction
﻿
This repository provides two standalone Python modules for extracting habitat-based heterogeneity features and topology-based intratumoral complexity features from 3D medical images and corresponding tumor masks.
﻿
The repository is intended for researchers who would like to integrate these feature extraction modules into their own preprocessing, batch processing, or machine learning pipelines.
﻿
## Repository Contents
﻿
- `cluster_features.py`  
  Extraction of **TLCRH** and **TSH** based on local radiomics-driven habitat clustering.
﻿
- `ptci_features.py`  
  Extraction of **PTCI**, **TFDI**, and **TCRI** based on persistent homology analysis.
﻿
## Overview
﻿
### TLCRH and TSH
﻿
`cluster_features.py` implements a habitat-based heterogeneity framework in which tumor subregions are not defined by raw intensity alone, but by clustering local radiomics feature vectors derived from intratumoral image patches.
﻿
- **TLCRH** is computed from the habitat map on the largest tumor slice and reflects 2D local spatial fragmentation.
- **TSH** is computed from the 3D habitat map of the whole tumor volume and reflects volumetric spatial heterogeneity.
﻿
### PTCI, TFDI, and TCRI
﻿
`ptci_features.py` implements a topology-based feature extraction framework using persistent homology.
﻿
- **PTCI** represents the overall normalized topologic burden of the tumor.
- **TFDI** quantifies the relative dominance of fragmentation-related topologic patterns.
- **TCRI** quantifies the relative dominance of higher-order complex topologic patterns.
﻿
## Expected Inputs
﻿
Both modules assume that the user has already prepared the following inputs:
﻿
- A 3D medical image array
- A 3D tumor mask array
- Matching image and mask dimensions
- A valid tumor foreground region within the mask
﻿
In most use cases, the image should be provided as a NumPy array and the mask should be a binary or boolean NumPy array of the same shape.
﻿
## Module Description
﻿
## 1. `cluster_features.py`
﻿
This module is designed for habitat-based heterogeneity analysis.
﻿
Main functionality includes:
﻿
- optional preprocessing integration for image and mask handling
- local patch-based radiomics feature extraction
- feature normalization before clustering
- K-means clustering to generate tumor habitat label maps
- 2D connected component analysis for TLCRH
- 3D connected component analysis for TSH
﻿
This module is intended to be called from an external script after image loading and mask preparation.
﻿
## 2. `ptci_features.py`
﻿
This module is designed for topology-based feature extraction.
﻿
Main functionality includes:
﻿
- identification of all 3D connected tumor components
- cropped region construction around tumor extent
- cubical complex construction
- persistent homology computation
- persistence filtering and normalization
- component-level and union-level topologic summaries
- derivation of PTCI, TFDI, and TCRI
﻿
This module can be used independently once the image array and mask array are available.
﻿
## Dependencies
﻿
The following Python packages are required:
﻿
- `numpy`
- `scipy`
- `scikit-learn`
- `SimpleITK`
- `pyradiomics`
- `gudhi`
- `pandas`
﻿
## Integration Note
﻿
This repository contains only the core feature extraction modules.  
It does **not** include:
﻿
- a complete batch-processing pipeline
- case matching logic
- Excel or CSV manifest handling
- image file I/O wrappers
- a full training or prediction framework
﻿
Users should prepare their own external scripts to:
﻿
1. load images and masks  
2. apply any desired preprocessing  
3. call the feature extraction functions  
4. save the extracted features for downstream analysis
﻿
## Intended Use
﻿
These modules are suitable for research workflows involving:
﻿
- intratumoral habitat analysis
- topology-based imaging biomarkers
- radiomics and heterogeneity modeling
- exploratory imaging biomarker development in oncology
﻿
## Citation and Acknowledgment
﻿
If you use these modules in academic work, please cite the associated methodological study or acknowledge the repository appropriately.
