/*
Written by Jonas Bauernfeind, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
}
*/
#pragma once
#include <eigen3/Eigen/Dense>
#include <iostream>
#include <fstream>
#include <math.h>
#include <casadi/casadi.hpp>
#include "risk_function.hpp"

using json = nlohmann::json;
using namespace std;
namespace fs = std::filesystem;
using namespace Eigen;
using namespace casadi;

class TestProtocol
{
    public:
        json config;
        TestProtocol();
        void readTestCaseFile(std::string);
        string toString(void);
        void getCaseFiles(std::string);
        vector<std::string> case_file_names;
        std::string case_folder_path;
        int next(void);
        std::string getCurrentFileName(void);
        void getCaseParameters(DMDict*);

    private:
        double y_e_c1;
        double y_e_c2;
        double y_e_Theta;
        double v_e;

        double mu_o_c1;
        double mu_o_c2;
        double mu_o_Theta;
        double mu_v_o;

        double sigma_conf_o_c1;
        double sigma_conf_o_c2;
        double sigma_conf_o_Theta;
        double sigma_v_o;
        double v_o_lb;
        double v_o_ub;

        int current_case;
        std::string filename;

        void parseParameters();
};