/*
Written by Leon Tolksdorf and Jonas Bauernfeind, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint} ,
  year    = {2025}
}
*/

#define _USE_MATH_DEFINES
#include <eigen3/Eigen/Dense>
#include <iostream>
#include <fstream>
#include <math.h>
#include <random>
#include <chrono>
#include <casadi/casadi.hpp>
#include "include/risk_function.hpp"
#include "include/parse_test_cases.hpp"

#define NUMBER_RISK_ARGS 21

using namespace Eigen;
using namespace std;
using namespace casadi;

/**
    @brief A function transitioning the object's position.

    This function transitions an object's position along a straight line, with
    a given angle theta, based on the initial conditions.

    @param obj Risk function arguments of the object to move.
    @param dt The time difference between the original and new position.
*/
void transitionObjects(DMDict* obj, double dt) {
    //extraction of risk function parameters for easier usage.
    double c_1 = (*obj)["_y_e"](0).scalar();
    double c_2 = (*obj)["_y_e"](1).scalar();
    double Theta = (*obj)["_y_e"](2).scalar();
    double v = (*obj)["_v_e"].scalar();
    double dc_1, dc_2, ddist;
    ddist = v * dt;
    dc_1 = ddist * cos(Theta);
    dc_2 = ddist * sin(Theta);
    (*obj)["_y_e"] = {c_1 + dc_1, c_2 + dc_2, Theta};
    c_1 = (*obj)["_mu_o"](0).scalar();
    c_2 = (*obj)["_mu_o"](1).scalar();
    Theta = (*obj)["_mu_o"](2).scalar();
    v = (*obj)["_mu_v_o"].scalar();
    ddist = v * dt;
    dc_1 = ddist * cos(Theta);
    dc_2 = ddist * sin(Theta);

    (*obj)["_mu_o"] = {c_1 + dc_1, c_2 + dc_2, Theta};
    return;
}

/**
    @brief Handler for chaning formats of risk function arguments.

    This function maps all risk function arguments onto a 2d array, which shall
    later on be used to save all data into a CSV file (other function).

    @param obj The risk function arguments object.
    @param res The pointer to a 2d array with 14 columns.
    @param pos The line number at which the data should be written.
*/
void parseRiskArguments(DMDict* obj, double res[][NUMBER_RISK_ARGS], int pos) {
    res[pos][2] = (*obj)["_y_e"](0).scalar();
    res[pos][3] = (*obj)["_y_e"](1).scalar();
    res[pos][4] = (*obj)["_y_e"](2).scalar();
    res[pos][5] = (*obj)["_v_e"].scalar();
    res[pos][6] = (*obj)["_mu_o"](0).scalar();
    res[pos][7] = (*obj)["_mu_o"](1).scalar();
    res[pos][8] = (*obj)["_mu_o"](2).scalar();
    res[pos][9] = (*obj)["_mu_v_o"].scalar();
    res[pos][10] = (*obj)["_sigma_conf"](0).scalar();
    res[pos][11] = (*obj)["_sigma_conf"](1).scalar();
    res[pos][12] = (*obj)["_sigma_conf"](2).scalar();
    res[pos][13] = (*obj)["_sigma_v"].scalar();
    res[pos][14] = (*obj)["_v_lb"].scalar();
    res[pos][15] = (*obj)["_v_ub"].scalar();
}

/**
 * @brief Print result array to CSV file.
 * 
 * This function reads the resulting array and prints the information into
 * a CSV file, to be later on analyzed. If the file name is not changed, data
 * will be overwritten and the old result file deleted.
 * 
 * @param res The resulting array created in function parseRiskArguments.
 * @param length The amount of lines to be included into the CSV.
 * @param name The name of the CSV file.
 */
int saveResToFile(double res[][NUMBER_RISK_ARGS], int length, string name) {
    ofstream result_file(name);
    result_file << "time_ms,calc_time_ms,y_e_c1,y_e_c2,y_e_Theta,v_e,mu_o_c1,"
                << "mu_o_c2,mu_o_Theta,mu_v_o,sigma_conf_c1,sigma_conf_c2,"
                << "sigma_conf_Theta,sigma_v,v_lb,v_ub,ego_risk,mcs_risk_rect,mcs_risk_circ,det_circ_risk,det_rect_risk\n";
    for (int i = 0; i < length; i++) {
        for (int f = 0; f < NUMBER_RISK_ARGS; f++) {
            result_file << (double) res[i][f];
            if (f < NUMBER_RISK_ARGS - 1) {
                result_file << ",";
            }
        }
        result_file << "\n";
    }
    result_file.close();
    return 0;
}

/**
 * @brief A function to check sigma values for lower bound exceptions and
 * adjust parameters to fit lower bounds.
 * 
 * @param obj Risk function parameters object.
 * @param config JSON configuration containing simulation parameters.
 */
void limitRiskFunctionArguments(DMDict* obj, json config) {
    double lb_sigma = config.at("lb_sigma").get<double>();
    (*obj)["_sigma_conf"](0) = std::max((*obj)["_sigma_conf"](0).scalar(), lb_sigma);
    (*obj)["_sigma_conf"](1) = std::max((*obj)["_sigma_conf"](1).scalar(), lb_sigma);
    (*obj)["_sigma_conf"](2) = std::max((*obj)["_sigma_conf"](2).scalar(), lb_sigma);
    (*obj)["_sigma_v"] = std::max((*obj)["_sigma_v"].scalar(), lb_sigma);
}

int main (void){
    int simulationTimeMs = 3000;
    int simulationSteps = 300;
    double results[simulationSteps][NUMBER_RISK_ARGS];

    //load config
    json config;
    string config_path =
        "../configs/default_config.json";
    ifstream file(config_path);
    file >> config;
    parameters paras;
    load_risk_paras(&paras, config);

    //single risk evaluation symbolic
    int ego_perspective = 0; 
    DMDict sto_riskfu_args, det_riskfu_args;
    cout << "Initializing risk function." << "\n";
    auto start = chrono::high_resolution_clock::now();
    RiskFunction f_risk = RiskFunction(ego_perspective, &paras); 
    auto end = std::chrono::high_resolution_clock::now();
    chrono::duration<double, std::milli> duration = end - start;
    cout << "Finished risk function initialization, calculation time: "
        << duration.count() << " ms." << endl;

    TestProtocol testcase;
    testcase.getCaseFiles("../testcases_ablation/"); 
    DM stoch_risk, det_circ_risk, det_rect_risk;
    VectorXd mu_x_o(4), x_e(4), sigma_o(4);
    double y_e[3], v_e, mu_o[3], mu_v_o, sigma_conf[3], sigma_v, v_lb, v_ub;
    double length_e = config.at("length_e").get<double>();
    double width_e = config.at("width_e").get<double>();
    double length_o = config.at("length_o").get<double>();
    double width_o = config.at("width_o").get<double>();
    Vector2d dim_o = {length_o, width_o};
    Vector2d dim_e = {length_e, width_e};
    int N_MCS_samples = 1000; 
    double risk_MCS_rect, risk_MCS_circ;
    while (testcase.next() == 0) {
        cout << testcase.toString();
        cout << endl;

        testcase.getCaseParameters(&sto_riskfu_args);
        det_riskfu_args["y1"] = sto_riskfu_args["_y_e"];
        det_riskfu_args["v1"] = sto_riskfu_args["_v_e"];
        det_riskfu_args["y2"] = sto_riskfu_args["_mu_o"];
        det_riskfu_args["v2"] = sto_riskfu_args["_mu_v_o"];       
        y_e[0] = double(sto_riskfu_args["_y_e"](0));
        y_e[1] = double(sto_riskfu_args["_y_e"](1));
        y_e[2] = double(sto_riskfu_args["_y_e"](2)); 
        v_e = double(sto_riskfu_args["_v_e"]);
        mu_o[0] = double(sto_riskfu_args["_mu_o"](0));
        mu_o[1] = double(sto_riskfu_args["_mu_o"](1));
        mu_o[2] = double(sto_riskfu_args["_mu_o"](2));
        mu_v_o = double(sto_riskfu_args["_mu_v_o"]);
        sigma_conf[0] = double(sto_riskfu_args["_sigma_conf"](0));
        sigma_conf[1] = double(sto_riskfu_args["_sigma_conf"](1));
        sigma_conf[2] = double(sto_riskfu_args["_sigma_conf"](2));
        sigma_v = double(sto_riskfu_args["_sigma_v"]);
        v_lb = double(sto_riskfu_args["_v_lb"]);
        v_ub = double(sto_riskfu_args["_v_ub"]);

        mu_x_o << mu_o[0], mu_o[1], mu_o[2], mu_v_o;
        x_e << y_e[0], y_e[1], y_e[2], v_e;
        sigma_o << sigma_conf[0], sigma_conf[1], sigma_conf[2], sigma_v;
        int counter = 0;

        for (float t = 0; t < simulationTimeMs;
            t += ((float) (simulationTimeMs / simulationSteps))) {
            cout << "simtime: " << t << endl;

            //stochastic risk funciton
            start = std::chrono::high_resolution_clock::now();
            stoch_risk = f_risk.f_stochastic_risk(sto_riskfu_args).at("stochastic_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;
            
            //deterministic risk given a circular shape approximation
            start = std::chrono::high_resolution_clock::now();
            det_circ_risk = f_risk.f_deterministic_circ_risk(det_riskfu_args).at("deterministic_circ_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;

            //deterministic risk given a rectangular shape approximation
            start = std::chrono::high_resolution_clock::now();
            det_rect_risk = f_risk.f_deterministic_rect_risk(det_riskfu_args).at("deterministic_rect_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;

            //Monte Carlo sampling given a circular shape approximation
            start = chrono::high_resolution_clock::now();
            risk_MCS_circ = MCS_circles(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;

            //Monte Carlo sampling given a rectangular shape approximation
            start = chrono::high_resolution_clock::now();
            risk_MCS_rect = MCS_rectangle(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;

            parseRiskArguments(&sto_riskfu_args, results, counter);
            results[counter][0] = t;
            results[counter][1] = duration.count();
            results[counter][NUMBER_RISK_ARGS - 5] = stoch_risk.scalar();
            results[counter][NUMBER_RISK_ARGS - 4] = risk_MCS_rect;
            results[counter][NUMBER_RISK_ARGS - 3] = risk_MCS_circ;
            results[counter][NUMBER_RISK_ARGS - 2] = det_circ_risk.scalar();
            results[counter][NUMBER_RISK_ARGS - 1] = det_rect_risk.scalar();


            cout << "Stochastic risk: " << stoch_risk << endl;
            cout << "MCS rect. approx. risk: " << risk_MCS_rect << endl;
            cout << "MCS circ. approx. risk: " << risk_MCS_circ << endl;
            cout << "Deterministic circle approx. risk: " << det_circ_risk << endl;
            cout << "Deterministic rect. approx. risk: " << det_rect_risk << endl;


            transitionObjects(&sto_riskfu_args, 
                            (simulationTimeMs / ((float) (1000*simulationSteps))));
            det_riskfu_args["y1"] = sto_riskfu_args["_y_e"];
            det_riskfu_args["v1"] = sto_riskfu_args["_v_e"];
            det_riskfu_args["y2"] = sto_riskfu_args["_mu_o"];
            det_riskfu_args["v2"] = sto_riskfu_args["_mu_v_o"];  
            y_e[0] = double(sto_riskfu_args["_y_e"](0));
            y_e[1] = double(sto_riskfu_args["_y_e"](1));
            y_e[2] = double(sto_riskfu_args["_y_e"](2)); 
            v_e = double(sto_riskfu_args["_v_e"]);
            mu_o[0] = double(sto_riskfu_args["_mu_o"](0));
            mu_o[1] = double(sto_riskfu_args["_mu_o"](1));
            mu_o[2] = double(sto_riskfu_args["_mu_o"](2));
            mu_v_o = double(sto_riskfu_args["_mu_v_o"]);
            sigma_conf[0] = double(sto_riskfu_args["_sigma_conf"](0));
            sigma_conf[1] = double(sto_riskfu_args["_sigma_conf"](1));
            sigma_conf[2] = double(sto_riskfu_args["_sigma_conf"](2));
            sigma_v = double(sto_riskfu_args["_sigma_v"]);
            v_lb = double(sto_riskfu_args["_v_lb"]);
            v_ub = double(sto_riskfu_args["_v_ub"]);

            mu_x_o << mu_o[0], mu_o[1], mu_o[2], mu_v_o;
            x_e << y_e[0], y_e[1], y_e[2], v_e;
            sigma_o << sigma_conf[0], sigma_conf[1], sigma_conf[2], sigma_v;

            counter++;
        }
        string fileName = filesystem::path(testcase.getCurrentFileName()).stem().string();
        saveResToFile(results, simulationSteps,
            "../results/res_ablation_" + fileName + ".csv");
    }
	return 0;
}