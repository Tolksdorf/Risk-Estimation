/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2026}
}
*/

#include <eigen3/Eigen/Dense>
#include <iostream>
#include <random>
#include <chrono>
#include <casadi/casadi.hpp>
#include "include/risk_function.hpp"

using namespace Eigen;
using namespace std;
using namespace casadi;

int main (void){

    //set exemplary variables
    double y_e[] = {0, 0, 0};        //ego configuration, in global coordinates
    double v_e = 15;                 //ego velocity
    double mu_o[] = {0, 0, 0};       //object mean configuration, in global coordinates
    double mu_v_o = 5;               //object velocity
    double sigma_conf[] = {1, 1, 1}; //standard deviation of object configuration
    double sigma_v = 1;              //standard deviation of object velocity
    double v_lb = 4.5;                 //lower velocity bound of mean object velocity
    double v_ub = 5.5;                //upper velocity bound of mean object velocity

    //load config
    json config;
    string config_path =
        "../configs/default_config.json";
    ifstream file(config_path);
    file >> config;
    parameters paras;
    load_risk_paras(&paras, config);

    //risk function initialization
    int ego_perspective = 0; 
    DMDict stochastic_riskfu_args, deterministic_riskfu_args;
    cout << "Initializing risk function." << "\n";
    auto start = chrono::high_resolution_clock::now();
    RiskFunction f_risk = RiskFunction(ego_perspective, &paras); 
    auto end = std::chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;
    cout << "Finished risk function initialization, calculation time: " << duration.count() << " ms." << " Estimating risk: "<<endl;
    start = std::chrono::high_resolution_clock::now();
  
    //evaluation of stochastic risk function
    stochastic_riskfu_args["_y_e"]        = {y_e[0], y_e[1], y_e[2]};
    stochastic_riskfu_args["_v_e"]        = v_e;
    stochastic_riskfu_args["_mu_o"]       = {mu_o[0], mu_o[1], mu_o[2]};
    stochastic_riskfu_args["_mu_v_o"]     = mu_v_o;
    stochastic_riskfu_args["_sigma_conf"] = {sigma_conf[0], sigma_conf[1], sigma_conf[2]};
    stochastic_riskfu_args["_sigma_v"]    = sigma_v;
    stochastic_riskfu_args["_v_lb"]       = v_lb;
    stochastic_riskfu_args["_v_ub"]       = v_ub;
    DM stochastic_risk = f_risk.f_stochastic_risk(stochastic_riskfu_args).at("stochastic_risk");
    end = chrono::high_resolution_clock::now();
    duration = end - start;
    cout << "- stochastic risk calculation: " << stochastic_risk << ", calculation time: " << duration.count() << " ms," << endl;

    //evaluation of deterministic risk function
    start = std::chrono::high_resolution_clock::now();
    deterministic_riskfu_args["y1"]      = {y_e[0], y_e[1], y_e[2]};
    deterministic_riskfu_args["v1"]      = v_e;
    deterministic_riskfu_args["y2"]      = {mu_o[0], mu_o[1], mu_o[2]};
    deterministic_riskfu_args["v2"]      = mu_v_o;
    DM deterministic_risk = f_risk.f_deterministic_risk(deterministic_riskfu_args).at("deterministic_risk");
    end = chrono::high_resolution_clock::now();
    duration = end - start;
    cout << "- deterministic risk calculation: " << deterministic_risk << ", calculation time: " << duration.count() << " ms." << endl;
	return 0;
	
}