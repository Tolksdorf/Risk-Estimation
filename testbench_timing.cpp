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

#define NUMBER_RISK_ARGS 28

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
    result_file << "time_ms,calc_time_ms,y_e_c1,y_e_c2,y_e_Theta,v_e,mu_o_c1," // 7
                << "mu_o_c2,mu_o_Theta,mu_v_o,sigma_conf_c1,sigma_conf_c2," //5
                << "sigma_conf_Theta,sigma_v,v_lb,v_ub,ego_risk,mcs_risk_rect," //6
                << "mcs_risk_circ,det_circ_risk,det_rect_risk,stoch_risk_time," //4
                << "MCS_circ_risk_time_10e3,MCS_rect_risk_time_10e3,MCS_circ_risk_time_10e4," //3
                << "MCS_rect_risk_time_10e4,det_circ_risk_time,det_rect_risk_time\n"; //3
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

double random_double(double min_val, double max_val) {
        static random_device rd;
        static mt19937 gen(rd());  //Mersenne Twister RNG
        std::uniform_real_distribution<double> dist(min_val, max_val);
        return dist(gen);
    }

int main (void){
    int N_MCS_samples; 

    for (int cyc = 0; cyc < 1; cyc++) {
        int simulationSteps = 1000;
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
        int obj_perspective = 1;

        DMDict sto_riskfu_args, det_riskfu_args;
        double y_e[3], v_e, mu_o[3], mu_v_o, sigma_conf[3], sigma_v, v_lb, v_ub;
        cout << "- initializing ego risk function." << "\n";
        auto start = chrono::high_resolution_clock::now();
        RiskFunction f_risk = RiskFunction(ego_perspective, &paras); 
        auto end = std::chrono::high_resolution_clock::now();
        chrono::duration<double, std::milli> init_duration = end - start;
        cout << "Initalizing ego risk function, calculation time: "
            << init_duration.count() << " ms." << endl;

        double avg_stoch_risk_time = 0, avg_det_rect_risk_time = 0, avg_det_circ_risk_time = 0, avg_MCS_rect_risk_time_10e3 = 0, avg_MCS_circ_risk_time_10e3 = 0, avg_MCS_rect_risk_time_10e4 = 0, avg_MCS_circ_risk_time_10e4 = 0;
        double stoch_risk_time = 0, det_rect_risk_time = 0, det_circ_risk_time = 0, MCS_rect_risk_time_10e3 = 0, MCS_circ_risk_time_10e3 = 0, MCS_rect_risk_time_10e4 = 0, MCS_circ_risk_time_10e4 = 0;

        DM stoch_risk, det_circ_risk, det_rect_risk;
        double risk_MCS_circ, risk_MCS_rect;
        double length_e = config.at("length_e").get<double>();
        double width_e = config.at("width_e").get<double>();
        double length_o = config.at("length_o").get<double>();
        double width_o = config.at("width_o").get<double>();
        Vector2d dim_o = {length_o, width_o};
        Vector2d dim_e = {length_e, width_e};

        
        VectorXd mu_x_o(4), x_e(4), sigma_o(4);

        chrono::duration<double, std::milli> duration;

        for (int i = 0; i < simulationSteps; i++) {
            sto_riskfu_args["_y_e"]        = {random_double(0, 20), random_double(0, 20), random_double(0, 20)};
            sto_riskfu_args["_v_e"]        = random_double(0, 20);
            sto_riskfu_args["_mu_o"]       = {random_double(0, 20), random_double(0, 20), random_double(0, 3.14)};
            sto_riskfu_args["_mu_v_o"]     = random_double(0, 20);
            sto_riskfu_args["_sigma_conf"] = {random_double(0, 2), random_double(0, 2), random_double(0, 2)};
            sto_riskfu_args["_sigma_v"]    = random_double(0, 2);
            sto_riskfu_args["_v_lb"]       = 0;
            sto_riskfu_args["_v_ub"]       = 20;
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
            //stochastic risk funciton
            start = std::chrono::high_resolution_clock::now();
            stoch_risk = f_risk.f_stochastic_risk(sto_riskfu_args).at("stochastic_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;
            avg_stoch_risk_time += duration.count();
            stoch_risk_time = duration.count();

            //deterministic risk given a circular shape approximation
            start = std::chrono::high_resolution_clock::now();
            det_circ_risk = f_risk.f_deterministic_circ_risk(det_riskfu_args).at("deterministic_circ_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;
            avg_det_circ_risk_time += duration.count();
            det_circ_risk_time = duration.count();

            //deterministic risk given a rectangular shape approximation
            start = std::chrono::high_resolution_clock::now();
            det_rect_risk = f_risk.f_deterministic_rect_risk(det_riskfu_args).at("deterministic_rect_risk");
            end = chrono::high_resolution_clock::now();
            duration = end - start;
            avg_det_rect_risk_time += duration.count();
            det_rect_risk_time = duration.count();

            N_MCS_samples = 1000; 
            //Monte Carlo sampling given a circular shape approximation for 10e3 samples
            start = chrono::high_resolution_clock::now();
            risk_MCS_circ = MCS_circles(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;
            avg_MCS_circ_risk_time_10e3 += duration.count();
            MCS_circ_risk_time_10e3 = duration.count();

            //Monte Carlo sampling given a rectangular shape approximation for 10e3 samples
            start = chrono::high_resolution_clock::now();
            risk_MCS_rect = MCS_rectangle(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;
            avg_MCS_rect_risk_time_10e3 += duration.count();
            MCS_rect_risk_time_10e3 = duration.count();

            N_MCS_samples = 10000; 
            //Monte Carlo sampling given a circular shape approximation for 10e4 samples
            start = chrono::high_resolution_clock::now();
            risk_MCS_circ = MCS_circles(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;
            avg_MCS_circ_risk_time_10e4 += duration.count();
            MCS_circ_risk_time_10e4 = duration.count();

            //Monte Carlo sampling given a rectangular shape approximation for 10e4 samples
            start = chrono::high_resolution_clock::now();
            risk_MCS_rect = MCS_rectangle(x_e, mu_x_o, sigma_o, dim_e, dim_o, N_MCS_samples, v_lb, v_ub, paras);
            end = std::chrono::high_resolution_clock::now();
            duration = end - start;
            avg_MCS_rect_risk_time_10e4 += duration.count();
            MCS_rect_risk_time_10e4 = duration.count();

            N_MCS_samples = 10000; 
            parseRiskArguments(&sto_riskfu_args, results, i);
            results[i][0] = i;
            results[i][1] = 0;
            results[i][NUMBER_RISK_ARGS - 1] = det_rect_risk_time;
            results[i][NUMBER_RISK_ARGS - 2] = det_circ_risk_time;
            results[i][NUMBER_RISK_ARGS - 3] = MCS_rect_risk_time_10e4;
            results[i][NUMBER_RISK_ARGS - 4] = MCS_circ_risk_time_10e4;
            results[i][NUMBER_RISK_ARGS - 5] = MCS_rect_risk_time_10e3;
            results[i][NUMBER_RISK_ARGS - 6] = MCS_circ_risk_time_10e3;
            results[i][NUMBER_RISK_ARGS - 7] = stoch_risk_time;
            results[i][NUMBER_RISK_ARGS - 8] = det_rect_risk.scalar();
            results[i][NUMBER_RISK_ARGS - 9] = det_circ_risk.scalar();
            results[i][NUMBER_RISK_ARGS - 10] = risk_MCS_circ;
            results[i][NUMBER_RISK_ARGS - 11] = risk_MCS_rect;
            results[i][NUMBER_RISK_ARGS - 12] = stoch_risk.scalar();

            int current_pro = (i*20) / simulationSteps;
            std::string outp = "";
            outp += "Currently at: [";
            for (int f = 0; f < 20; f++) {
                if (f <= current_pro) {
                    outp += ">";
                } else {
                    outp += " ";
                }
            }
            outp += "] ";
            outp += std::to_string(i+1);
            outp += "/";
            outp += std::to_string(simulationSteps);
            cout << outp << ".\r";
        }
        cout << endl;
        saveResToFile(results, simulationSteps,
            "../timing/res_timing_" + std::to_string(init_duration.count()) + ".csv");
        cout << "Saved as timing/tres_timing_" << std::to_string(init_duration.count()) << ".csv" << endl;
        cout << "Avg. stochastic risk time: " << avg_stoch_risk_time / (float) simulationSteps << " ms." << endl;
        cout << "Avg. deterministic circular risk time: " << avg_det_circ_risk_time / (float) simulationSteps << " ms." << endl;
        cout << "Avg. deterministic rectangular risk time: " << avg_det_rect_risk_time / (float) simulationSteps << " ms." << endl;
        cout << "Avg. MCS circular risk time, 1000 samples: " << avg_MCS_circ_risk_time_10e3 / (float) simulationSteps << " ms." << endl;
        cout << "Avg. MCS rectangular risk time, 1000 samples: " << avg_MCS_rect_risk_time_10e3 / (float) simulationSteps << " ms." << endl;
        cout << "Avg. MCS circular risk time, 10000 samples: " << avg_MCS_circ_risk_time_10e4 / (float) simulationSteps << " ms." << endl;
        cout << "Avg. MCS rectangular risk time, 10000 samples: " << avg_MCS_rect_risk_time_10e4 / (float) simulationSteps << " ms." << endl;

    }
	return 0;
}