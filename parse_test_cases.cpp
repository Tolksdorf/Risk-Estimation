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
#include <filesystem>
#include "include/parse_test_cases.hpp"
#include "include/risk_function.hpp"

TestProtocol::TestProtocol() {

};

/**
 * @brief This function loads new starting conditions into the object. It
 * therefore iterates through all known test case files within the in
 * getCaseFiles function given folder.
 * 
 * @return Status of computation:
 * 
 *       1 -> all files were called once.
 * 
 *      -1 -> amount of parsed test case file paths equal or below zero.
 * 
 *       0 -> successfully loaded new test case file.
 */
int TestProtocol::next() {
    if (current_case >= case_file_names.size()) {
        return 1;
    } else if (0 >= case_file_names.size()) {
        return -1;
    }
    readTestCaseFile(case_folder_path + case_file_names[current_case]);
    filename = case_file_names[current_case];
    current_case++;
    return 0;
}

/**
 * @brief A function to check the folder at the given path for test case files.
 * All found file paths are written into a vector so that iteration with next()
 * is possible.
 * 
 * @param folder_path Path to the folder which is check for test case files.
 */
void TestProtocol::getCaseFiles(std::string folder_path) {
    case_folder_path = folder_path;
    try {
        for (auto& entry : fs::directory_iterator(folder_path)) {
            case_file_names.push_back(entry.path().filename());
        }
    } catch (const fs::filesystem_error& e) {
        cerr << "Error: " << e.what() << endl;
    } catch (const std::exception& e) {
        std::cerr << "General error: " << e.what() << endl;
    }
    current_case = 0;
}

/**
 * @brief A simple function to parse potential text handed over in the json
 * configuration file. It takes a string and tries to extract data in the
 * format '[num]/[denum] [PI/E]'.
 * 
 * @param expr String from json file to be parsed.
 * @return The double value parsed from the expr string.
 */
double parseExpression(const std::string& expr) {
    std::map<std::string, double> constants = {
        {"PI", M_PI},
        {"E",  M_E}
    };
    std::istringstream inp(expr);
    double num = 1.0;
    double denum = 1.0;
    std::string token;

    if (std::getline(inp, token, '/')) {
        num = std::stod(token);
        if (inp.peek() != EOF) {
            if (std::getline(inp, token, ' ')) {
                denum = std::stod(token);
            }
        }
    }

    std::string constName;
    if (inp >> constName) {
        auto it = constants.find(constName);
        if (it != constants.end()) {
            return (num / denum) * it->second;
        }
        throw std::runtime_error("Unknown constant: " + constName);
    }
    return num / denum;
}

/**
 * @brief A private function to transfer data from the json config handed to the
 * instance of the object when calling TestProtocol::readTestCaseFile. All
 * values are private and will only be used to define a single test case.
 */
void TestProtocol::parseParameters() {
    y_e_c1 = config.at("y_e_c1").get<double>();
    y_e_c2 = config.at("y_e_c2").get<double>();

    if (config["y_e_Theta"].is_number()){
        y_e_Theta = config.at("y_e_Theta").get<double>();
    } else if (config["y_e_Theta"].is_string()) {
        y_e_Theta = parseExpression(config["y_e_Theta"]);
    }
    
    v_e = config.at("v_e").get<double>();

    mu_o_c1 = config.at("mu_o_c1").get<double>();
    mu_o_c2 = config.at("mu_o_c2").get<double>();
    
    if (config["mu_o_Theta"].is_number()){
        mu_o_Theta = config.at("mu_o_Theta").get<double>();
    } else if (config["mu_o_Theta"].is_string()) {
        mu_o_Theta = parseExpression(config["mu_o_Theta"]);
    }

    mu_v_o = config.at("mu_v_o").get<double>();

    sigma_conf_o_c1 = config.at("sigma_conf_o_c1").get<double>();
    sigma_conf_o_c2 = config.at("sigma_conf_o_c2").get<double>();
    sigma_conf_o_Theta = config.at("sigma_conf_o_Theta").get<double>();
    sigma_v_o = config.at("sigma_v_o").get<double>();
    v_o_lb = config.at("v_o_lb").get<double>();
    v_o_ub = config.at("v_o_ub").get<double>();
}

/**
 * @brief A function to read a json config file and start the parsing of given
 * parameters into the object instances attributes.
 * 
 * @param path The path to the json config file.
 */
void TestProtocol::readTestCaseFile(std::string path) {
    ifstream scenarioDefinitionFile(path);
    scenarioDefinitionFile >> config;
    scenarioDefinitionFile.close();

    parseParameters();
    return;
}

/**
 * @brief Simple function to insert the current test case configuration into
 * the shape of the risk function parameters needed in the main loop.
 * 
 * @param obj A risk function parameter DMDict pointer to the parameters which
 * should be updated.
 */
void TestProtocol::getCaseParameters(DMDict* obj) {
    (*obj)["_y_e"] = {y_e_c1, y_e_c2, y_e_Theta};
    (*obj)["_v_e"] = v_e;
    (*obj)["_mu_o"] = {mu_o_c1, mu_o_c2, mu_o_Theta};
    (*obj)["_mu_v_o"] = mu_v_o;
    (*obj)["_sigma_conf"] = {sigma_conf_o_c1, sigma_conf_o_c2, sigma_conf_o_Theta};
    (*obj)["_sigma_v"] = sigma_v_o;
    (*obj)["_v_lb"] = v_o_lb;
    (*obj)["_v_ub"] = v_o_ub;
}

/**
 * @brief Getter for current file name.
 * @return The file name of the currently loaded test case configuration.
 */
std::string TestProtocol::getCurrentFileName() {
    return filename;
}

/**
 * @brief A function to build a string containing all parameters needed to
 * configure a starting situation for the risk calculation.
 * 
 * @return A string containing all information about the starting conditions.
 */
string TestProtocol::toString(void) {
    string ret_value = "Starting parameters for " + filename + ": \n";
    ret_value += "y_e_c1: ";
    ret_value += to_string(y_e_c1);
    ret_value += "\n";
    ret_value += "y_e_c2: ";
    ret_value += to_string(y_e_c2);
    ret_value += "\n";
    ret_value += "y_e_Theta: ";
    ret_value += to_string(y_e_Theta);
    ret_value += "\n";
    ret_value += "v_e: ";
    ret_value += to_string(v_e);
    ret_value += "\n";
    ret_value += "mu_o_c1: ";
    ret_value += to_string(mu_o_c1);
    ret_value += "\n";
    ret_value += "mu_o_c2: ";
    ret_value += to_string(mu_o_c2);
    ret_value += "\n";
    ret_value += "mu_o_Theta: ";
    ret_value += to_string(mu_o_Theta);
    ret_value += "\n";
    ret_value += "mu_v_o: ";
    ret_value += to_string(mu_v_o);
    ret_value += "\n";
    ret_value += "sigma_conf_o_c1: ";
    ret_value += to_string(sigma_conf_o_c1);
    ret_value += "\n";
    ret_value += "sigma_conf_o_c2: ";
    ret_value += to_string(sigma_conf_o_c2);
    ret_value += "\n";
    ret_value += "sigma_conf_o_Theta: ";
    ret_value += to_string(sigma_conf_o_Theta);
    ret_value += "\n";
    ret_value += "sigma_v_o: ";
    ret_value += to_string(sigma_v_o);
    ret_value += "\n";
    ret_value += "v_o_lb: ";
    ret_value += to_string(v_o_lb);
    ret_value += "\n";
    ret_value += "v_o_ub: ";
    ret_value += to_string(v_o_ub);
    ret_value += "\n";
    return ret_value;
}
