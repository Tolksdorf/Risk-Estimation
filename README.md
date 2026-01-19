# Risk-Estimation
Tested with Ubuntu 22.04, gcc 12.1.0, and CMake 3.30.5, python 3.10.12.
Dependencies:  
- [Eigen](https://eigen.tuxfamily.org/index.php?title=Main_Page)

  ```
  sudo apt install -y libeigen3-dev
  ```
- CasADi, built from source, see [here](https://github.com/casadi/casadi/wiki/InstallationLinux).  

After installing CasaDi, configure the library path as: 
```
echo "export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib/" >> $HOME/.bashrc && \
source $HOME/.bashrc
```
The package is ready to be built, so go to the directory where this repo is located and run:
```
mkdir build && cd build && cmake .. && make
```
To test the risk estimation, we provide two interfaces. Either one can directly test the C++ implementation, or use the python interface that uses ctypes to interface with the C++ build.
The stand-alone C++ implmentation can be tested using the cpp_testbench, hence: 
```
./cpp_testbench.out
```
To test the C++ via the python interface, run:
```
python python_interface_testbench.py
```

For documentation, please see our paper on [arXiv](https://arxiv.org/abs/2505.21161). Cite it as:

```
@article{RiskEstimation,
  title = {Risk Estimation For Automated Driving},
  author = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint} ,
  year = {2026}
}
```
