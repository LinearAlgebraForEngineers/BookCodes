# Linear Algebra for Engineers

**MATLAB and Python Source Codes**

This repository contains the MATLAB and Python source codes accompanying
the book *Linear Algebra for Engineers*.

The codes illustrate the mathematical concepts, numerical methods and
computational examples presented throughout the book. They are intended
to help readers reproduce the results, experiment with the algorithms
and develop a practical understanding of linear algebra and its
engineering applications.

## Authors

-   Aizagirre
-   Maestro
-   Ietxeberria

## Repository Structure

The source codes are organized according to the appendices of the book.

``` text
LinearAlgebraForEngineers/
│
├── Appendix_01_Matrices/
│   ├── MATLAB/
│   │   ├── MatMultBlock.m
│   │   └── Readme.txt
│   │
│   └── Python/
│       ├── MatMultBlock.py
│       └── Readme.txt
│
└── README.md
```

Additional appendices and computational examples will be incorporated
progressively.

## Programming Languages

### MATLAB

MATLAB implementations are provided as `.m` files.

To execute an example:

1.  Open MATLAB.
2.  Navigate to the corresponding appendix directory.
3.  Run the desired `.m` file.

### Python

Python implementations are provided as `.py` files.

The examples use NumPy for numerical computations.

To execute an example, install the required package:

``` bash
pip install numpy
```

Then run:

``` bash
python MatMultBlock.py
```

## Appendix 1.A -- Block Multiplication

This example illustrates block matrix multiplication using MATLAB and
Python.

It compares the direct multiplication of two partitioned matrices with
the equivalent computation using their individual submatrices.

Both implementations produce the same numerical result.

## Reproducibility

The source codes are provided to facilitate reproducibility and
experimentation with the computational examples discussed in the book.

Readers are encouraged to modify the programs, test alternative examples
and explore the numerical methods.

## Citation

If you use these codes in academic work, please cite the accompanying
book:

*Aizagirre, Maestro and Ietxeberria, Linear Algebra for Engineers.*

## License

The licensing terms for the source code will be specified in this
repository.

## Updates

Additional MATLAB and Python implementations will be added as the
corresponding appendices are incorporated into the repository.
