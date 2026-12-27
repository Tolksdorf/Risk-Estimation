/*
Written by Jonas Bauernfeind, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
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

#define NUMBER_RISK_ARGS 1

using namespace Eigen;
using namespace std;
using namespace casadi;

/**
    @brief A function transitioning an object's position.

    This function transitions an object's position along a straight line, in
    a given angle Theta, based on the original conditions extracted from obj.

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
    result_file << "stochastic_risk_init_time\n"; //1
    for (int i = 0; i < length; i++) {
        for (int f = 0; f < NUMBER_RISK_ARGS; f++) {
            result_file << (double) res[i][f];
            cout << "res[0][0]: " << res[0][0] << endl;
            cout << "saving: " << (double) res[i][f] << ", in: " << i << ", " << f <<endl;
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

double random_double(double min_val, double max_val) {
        static random_device rd;
        static mt19937 gen(rd());  //Mersenne Twister RNG
        std::uniform_real_distribution<double> dist(min_val, max_val);
        return dist(gen);
    }

int main (void){
    int N_inits = 100;
    double init_time;
    double results[0][NUMBER_RISK_ARGS];

    for (int cyc = 0; cyc < N_inits; cyc++) {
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
        cout << "- initializing ego risk function, init run nbr: " << cyc << "\n";
        auto start = chrono::high_resolution_clock::now();
        RiskFunction f_risk = RiskFunction(ego_perspective, &paras); 
        auto end = std::chrono::high_resolution_clock::now();
        chrono::duration<double, std::milli> init_duration = end - start;
        init_time += init_duration.count();
        cout << "Initalizing ego risk function, calculation time: "
            << init_duration.count() << " ms." << endl;

    
        cout << endl;

    }
    results[0][0] = init_time/static_cast<double>(N_inits);
    cout << "Average initialization time: " << results[0][0] << " ms, for " << N_inits << "initializations." << endl;
    saveResToFile(results, 1,
            "../timing/res_timing_init_" + std::to_string(init_time/static_cast<double>(N_inits)) + ".csv");
        cout << "Saved as timing/tres_timing_init_" << std::to_string(init_time/static_cast<double>(N_inits)) << ".csv" << endl;
	return 0;
}