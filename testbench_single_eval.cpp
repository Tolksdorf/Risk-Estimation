/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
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
    double y_e[] = {15.15, 0, 0};        //ego configuration, in global coordinates
    double v_e = 15;                 //ego velocity.
    double mu_o[] = {15.05, 0, 0};       //object mean configuration, in global coordinates
    double mu_v_o = 5;               //object velocity
    double sigma_conf[] = {0.5, 0.5, 0.5}; //standard deviation of object configuration
    double sigma_v = 0.5;              //standard deviation of object velocity
    double v_lb = 0;                 //lower velocity bound of mean object velocity
    double v_ub = 10;                //upper velocity bound of mean object velocity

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
  
    //evaluation of stochastic risk function
    stochastic_riskfu_args["_y_e"]        = {y_e[0], y_e[1], y_e[2]};
    stochastic_riskfu_args["_v_e"]        = v_e;
    stochastic_riskfu_args["_mu_o"]       = {mu_o[0], mu_o[1], mu_o[2]};
    stochastic_riskfu_args["_mu_v_o"]     = mu_v_o;
    stochastic_riskfu_args["_sigma_conf"] = {sigma_conf[0], sigma_conf[1], sigma_conf[2]};
    stochastic_riskfu_args["_sigma_v"]    = sigma_v;
    stochastic_riskfu_args["_v_lb"]       = v_lb;
    stochastic_riskfu_args["_v_ub"]       = v_ub;
    start = std::chrono::high_resolution_clock::now();
    DM stochastic_risk = f_risk.f_stochastic_risk(stochastic_riskfu_args).at("stochastic_risk");
    end = chrono::high_resolution_clock::now();
    DM _sto_debug_var1 = f_risk.f_stochastic_risk(stochastic_riskfu_args).at("_debug_var1");
    DM _sto_debug_var2 = f_risk.f_stochastic_risk(stochastic_riskfu_args).at("_debug_var2");
    duration = end - start;

    cout << "- stochastic circ. risk calculation: " << stochastic_risk << ", calculation time: " << duration.count() << " ms," << endl;

    //evaluation of deterministic risk function
    start = std::chrono::high_resolution_clock::now();
    deterministic_riskfu_args["y1"]      = {y_e[0], y_e[1], y_e[2]};
    deterministic_riskfu_args["v1"]      = v_e;
    deterministic_riskfu_args["y2"]      = {mu_o[0], mu_o[1], mu_o[2]};
    deterministic_riskfu_args["v2"]      = mu_v_o;
    DM deterministic_circ_risk = f_risk.f_deterministic_circ_risk(deterministic_riskfu_args).at("deterministic_circ_risk"); 
    end = chrono::high_resolution_clock::now();
    duration = end - start;
    cout << "- deterministic circ. risk calculation: " << deterministic_circ_risk << ", calculation time: " << duration.count() << " ms." << endl;

    start = std::chrono::high_resolution_clock::now();
    DM deterministic_rect_risk = f_risk.f_deterministic_rect_risk(deterministic_riskfu_args).at("deterministic_rect_risk");
    end = chrono::high_resolution_clock::now();
    duration = end - start;

    cout << "- deterministic rect. risk calculation: " << deterministic_rect_risk << ", calculation time: " << duration.count() << " ms." << endl;


    //Monte Carlo sampling on rectangles
    VectorXd mu_x_o(4), x_e(4), sigma_o(4);
    mu_x_o << mu_o[0], mu_o[1], mu_o[2], mu_v_o;
    x_e << y_e[0], y_e[1], y_e[2], v_e;
    sigma_o << sigma_conf[0], sigma_conf[1], sigma_conf[2], sigma_v;
    double length_e = config.at("length_e").get<double>();
    double width_e = config.at("width_e").get<double>();
    double length_o = config.at("length_o").get<double>();
    double width_o = config.at("width_o").get<double>();

    Vector2d dim_o = {length_o, width_o};
    Vector2d dim_e = {length_e, width_e};
    int N_MCS_samples = 1000; 

    start = chrono::high_resolution_clock::now();
    double risk_MCS_rect = MCS_rectangle(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    cout << "- MCS rect. risk calculation: " << risk_MCS_rect << ", calculation time: " << duration.count() << " ms." << endl;

    start = chrono::high_resolution_clock::now();
    double risk_MCS_circ = MCS_circles(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
    end = std::chrono::high_resolution_clock::now();
    duration = end - start;
    cout << "- MCS circ. risk calculation: " << risk_MCS_circ << ", calculation time: " << duration.count() << " ms." << endl;

	return 0;
	
}