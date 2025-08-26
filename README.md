# Factors Influencing Accuracy of Estimating Position of Objects in a Multi-Camera System

**Authors:**  
Krzysztof Klimaszewski<sup>1</sup>, Tomasz Grajek<sup>1</sup>, Krzysztof Wegner<sup>2</sup>  
<sup>1</sup>Poznan University of Technology, Poznań, Poland  
<sup>2</sup>Mucha sp. z o.o., Poznań, Poland  

📄 [DOI: 10.26636/jtit.2024.2.1457](https://doi.org/10.26636/jtit.2024.2.1457)

---

## Overview

This repository contains a Python re-implementation of the theoretical and experimental analysis presented in the referenced paper. The original work investigates the accuracy of estimating the 3D position of objects using passive multi-camera systems, relying on digital cameras and image processing techniques. This approach is especially useful where active systems are impractical or too expensive.

### Main Factors Studied

- Spatial arrangement of cameras  
- Physical resolution of sensors  
- Real-time performance constraints (high frame rates)  

The paper pays special attention to three-camera configurations and provides formulas to predict theoretical accuracy limits. These findings are validated experimentally.

---

## Keywords

- 3D imaging  
- Measurement accuracy  
- Optical imaging  
- Stereovision  
- Multi-camera systems

---

## Python Re-Implementation

This repository re-implements key mathematical methods from the original work, including:

- Singular Value Decomposition (SVD)
- QR Decomposition
- Solving Normal Equations

The code enables further experimentation and validation of the theoretical results.

---


## Citation
Original Paper

```
Klimaszewski, K., Grajek, T., & Wegner, K. (2024). Factors Influencing Accuracy of Estimating Position of Objects in a Multi-Camera System. Journal of Telecommunications and Information Technology, 2, 1457. https://doi.org/10.26636/jtit.2024.2.1457
```

---
