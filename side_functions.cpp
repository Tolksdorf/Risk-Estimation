/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
}
*/

#define _USE_MATH_DEFINES
#include <cmath>
#include <iostream>
#include <vector>
#include <eigen3/Eigen/Dense>
#include <casadi/casadi.hpp>
#include "include/risk_function.hpp"

#define DEBUG 0

using namespace std;
using namespace Eigen;
using namespace casadi;

void load_risk_paras(parameters* values, json config) {
    //loads value from the configuration file and checks its values.
    values->m_e = config.at("m_e").get<double>();
    if (values->m_e <= 0.0){
        throw invalid_argument("Invalid ego vehicle mass. m_e must be >= 0.0.");
    }
    values->m_o = config.at("m_o").get<double>();
    if (values->m_o <= 0.0){
        throw invalid_argument("Invalid object vehicle mass. m_o must be >= 0.0.");
    }
    double length_e = config.at("length_e").get<double>();
    if (length_e <= 0.0){
        throw invalid_argument("Invalid ego vehicle length. length_e must be > 0.0.");
    }
    double width_e = config.at("width_e").get<double>();
    if (width_e <= 0.0){
        throw invalid_argument("Invalid ego vehicle width. width_e must be > 0.0.");
    }
    double length_o = config.at("length_o").get<double>();
    if (length_o <= 0.0){
        throw invalid_argument("Invalid object vehicle length. length_o must be > 0.0.");
    }
    double width_o = config.at("width_o").get<double>();
    if (width_o <= 0.0){
        throw invalid_argument("Invalid object vehicle width. width_o must be > 0.0.");
    }
    values->N_co = config.at("N_co").get<int>();
    if (values->N_co <= 0){
        throw invalid_argument("Invalid number of object vehicle circles. N_co must be > 0.");
    }
    values->N_ce = config.at("N_ce").get<int>();
    if (values->N_ce <= 0){
        throw invalid_argument("Invalid number of ego vehicle circles. N_ce must be > 0.");
    }
    values->N_beta = config.at("N_beta").get<int>();
    if (values->N_beta <= 0){
        throw invalid_argument("Invalid number of wrapped Gaussian windings. N_beta must be > 0.");
    }
    values->Nbr_samples_dim = config.at("Nbr_samples_dim").get<int>();
    if (values->Nbr_samples_dim <= 0){
        throw invalid_argument("Invalid number of samples for numerical integration. Nbr_samples_dim must be > 0.");
    }
    values->integral_method = config.at("integral_method").get<int>(); 
    if (values->integral_method != 1 && values->integral_method != 2){
        throw invalid_argument("Invalid integration method selected. Set either integral_method = 1 for trapezoidal or integration_method = 2 for Simpson.");
    }
    double radius_e = sqrt(pow(0.5 * length_e / (values->N_ce), 2) + pow(width_e, 2)/ 4);
    double radius_o = sqrt(pow(0.5 * length_o / (values->N_co), 2) + pow(width_o, 2)/ 4);
    values->d_ce = 2 * sqrt(pow(radius_e, 2) - pow(width_e, 2)/ 4);
    values->d_co = 2 * sqrt(pow(radius_o, 2) - pow(width_o, 2)/ 4);
    values->R = radius_e + radius_o;
    auto sev_e_json = config.at("severity_weighting_e");
    if (sev_e_json.size() <= values->N_ce) {
        throw invalid_argument("Invalid severity_weighting_e size. Number of rows must be >= N_ce");
    }
    for (int i = 0; i < sev_e_json.size(); ++i) {
        if (sev_e_json.at(i).size() <= values->N_co) {
            throw invalid_argument("Invalid severity_weighting_e size. Number of columns must be >= N_co");
        }
    }
    auto sev_o_json = config.at("severity_weighting_o");
    if (sev_o_json.size() <= values->N_ce) {
        throw invalid_argument("Invalid severity_weighting_o size. Number of rows must be >= N_ce");
    }
    for (int i = 0; i < sev_e_json.size(); ++i) {
        if (sev_o_json.at(i).size() <= values->N_co) {
            throw invalid_argument("Invalid severity_weighting_o size. Number of columns must be >= N_co");
        }
    }
    for (int i = 0; i < values->N_ce; i++) {
        for (int j = 0; j < values->N_co; j++) {
            values->severity_weighting_e[i][j] = sev_e_json.at(i).at(j).get<double>();
            values->severity_weighting_o[i][j] = sev_o_json.at(i).at(j).get<double>();
        }
    }
}

vector<double> RiskFunction::_local_vehicle_coords(vector<double>  ye, vector<double> yp){
    //transform any configuration to local vehicle coordiantes
    double dx = yp[0] - ye[0];
    double dy = yp[1] - ye[1];
    double dtheta = yp[2] - ye[2];
    double cos_theta = cos(-ye[2]);
    double sin_theta = sin(-ye[2]);
    double local_x = cos_theta * dx - sin_theta * dy;
    double local_y = sin_theta * dx + cos_theta * dy;
    return {local_x, local_y, dtheta};
}

SX RiskFunction::_local_vehicle_coords_SX(SX ye, SX yp){
    //transform any configuration to local vehicle coordiantes
    SX dx = yp(0) - ye(0);
    SX dy = yp(1) - ye(1);
    SX dtheta = yp(2) - ye(2);
    SX cos_theta = cos(-ye(2));
    SX sin_theta = sin(-ye(2));
    SX local_x = cos_theta * dx - sin_theta * dy;
    SX local_y = sin_theta * dx + cos_theta * dy;
    return SX::vertcat({local_x, local_y, dtheta});
}

SX RiskFunction::_eigenToCasadiSX(const MatrixXd& eigen_mat) {
    //note that this function is mainly used to convert Eigen::VectorXd to SX. As this type is also allowed 
    int rows = eigen_mat.rows();
    int cols = eigen_mat.cols();
    vector<double> data(eigen_mat.data(), eigen_mat.data() + eigen_mat.size());
    return SX::reshape(SX(data), rows, cols);
}

MX RiskFunction::_eigenToCasadiMX(const MatrixXd& eigen_mat) {
    //create an MX matrix with the same dimensions as the Eigen matrix
    MX casadi_matrix = MX::zeros(eigen_mat.rows(), eigen_mat.cols());
    for (int i = 0; i < eigen_mat.rows(); ++i) {
        for (int j = 0; j < eigen_mat.cols(); ++j) {
            casadi_matrix(i, j) = eigen_mat(i, j);
        }
    }
    return casadi_matrix;
}

MatrixXd RiskFunction::_DMToEigen(const DM& dm) {
    //very slow!
    int rows = dm.size1();
    int cols = dm.size2();
    Eigen::MatrixXd eigen_mat(rows, cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            eigen_mat(i, j) = static_cast<double>(dm(i, j));
        }
    }
    return eigen_mat;
}

VectorXd RiskFunction::_mod_2pi(VectorXd vec){
    return vec.array().unaryExpr([](double x) {return fmod(x, 2.0 * M_PI);});
}

VectorXd RiskFunction::_modified_mod(VectorXd bound){
    //usually mod(N*pi, 2*pi) = 0, this function returns 2*pi instead otherwise collision angle intervals of [0, 2*pi] would collaps.
    bound = (_mod_2pi(bound).array() == 0 && bound.array() > 2*M_PI).select(2*M_PI, bound); //for all positive multiples of pi
    return (bound.array() > 2*M_PI).select(_mod_2pi(bound).array(), bound);
}

SX RiskFunction::_trapezoidal_2Dintegral(SX vector){
    SX val = 0;
    SX integral_value = 0;
    int r_phi_count = 0;

    for(int i_phi = 0; i_phi < _paras.Nbr_samples_dim; ++i_phi)
    {
        for(int j_r = 0; j_r < _paras.Nbr_samples_dim; ++j_r)
        {
            val = vector(r_phi_count);
            // note: for a 2D gird, all four corners are weighted by 1/4 (see first for if statements). The sides of the grid, excluding the corners, 
            // are weighted by 1/2 (see next four if statements). All remaining points are weighted by 1 (no if statements required).
            if(i_phi == 0 || i_phi == (_paras.Nbr_samples_dim - 1)){
                val *= 0.5;
            }
            if(j_r == 0 || j_r == (_paras.Nbr_samples_dim - 1)){
                val *= 0.5;
            }
            integral_value += val;
            r_phi_count++;
        }
    }
    return integral_value * _h_r * _h_phi;
}

SX RiskFunction::_Simpson_2Dintegral(SX vector){
    SX val = SX::zeros(_paras.Nbr_samples_dim,1);
    SX integral_value = 0;
    int r_phi_count = 0;
    for (int i_phi = 0; i_phi < _paras.Nbr_samples_dim; i_phi++){

        for(int j_r = 0; j_r < _paras.Nbr_samples_dim; j_r++){

            if (j_r == 0 || j_r == _paras.Nbr_samples_dim - 1){
                val(i_phi) +=  vector(r_phi_count);
            } else if (j_r % 2 == 0){
                val(i_phi) += 2 * vector(r_phi_count);
            } else{
                val(i_phi) += 4 * vector(r_phi_count);
            }
            r_phi_count++;
        }
        val(i_phi) = val(i_phi) * _h_r / 3.0;
        if(i_phi == 0 || i_phi == _paras.Nbr_samples_dim - 1){
            integral_value += val(i_phi);

        } else if (i_phi % 2 == 0){
            integral_value += 2 * val(i_phi);

        } else {
            integral_value += 4 * val(i_phi);
        } 
    }
    return integral_value * _h_phi / 3.0;
}

static vector<double> symmetric_dists(int N, double d)
{
    vector<double> dist(N);
    const double center = (N - 1) / 2.0;

    for (int i = 0; i < N; ++i) {
        dist[i] = (i - center) * d;
    }
    return dist;
}

void RiskFunction::_get_distances(vector<double>* dists_e, vector<double>* dists_o)
{
    *dists_e = symmetric_dists(_paras.N_ce, _paras.d_ce);
    *dists_o = symmetric_dists(_paras.N_co, _paras.d_co);
}

SX RiskFunction::_stochastic_severity_function(int ego_cir_nr, int obj_cir_nr){
    double c1 = _W_s * 0.5 * ((_paras.m_e * _paras.m_o) / (_paras.m_e + _paras.m_o));
    SX c2 = -_mu_v_o / _sigma_v;
    SX c3 = 1.0 / _sigma_v;
    SX I_1 = pow(_v_e, 2) / 2.0 * (erf((_v_ub - _mu_v_o)/ sqrt(2)) - erf((_v_lb - _mu_v_o)/ sqrt(2)));
    SX I_2 = 1.0 / (_sigma_v * pow(c3, 3)) * (
        (pow(c2, 2) + 1.0) / 2.0 * (erf((c2 + c3 * _v_ub)/ sqrt(2)) - erf((c2 + c3 * _v_lb)/ sqrt(2))) +
        1 / sqrt(2 * M_PI) * ((c2 - c3 * _v_ub) * exp(-0.5 * pow((c2 + c3 * _v_ub), 2)) - (c2 - c3 * _v_lb) * exp(-0.5 * pow((c2 + c3 * _v_lb), 2))));   
    SX s_mat = SX(3,3);
    
    s_mat(0,0) = I_1 + I_2;
    s_mat(0,1) = I_1;
    s_mat(0,2) = abs(I_1 - I_2);
    s_mat(1,0) = I_2;
    s_mat(1,1) = 1;
    s_mat(1,2) = 1;

    s_mat(2,0) = abs(I_2 - I_1);
    s_mat(2,1) = 1;
    s_mat(2,2) = 1;

    return (c1 * s_mat(ego_cir_nr-1, obj_cir_nr-1));
}

SX RiskFunction::_deterministic_severity_function(int ego_cir_nr, int obj_cir_nr){
    SX s_mat = SX(3,3);
    double c =  _W_s * _paras.m_e * _paras.m_o / (2.0 * (_paras.m_e + _paras.m_o));
    s_mat(0,0) = _v1*_v1 + _v2*_v2;
    s_mat(0,1) = _v1*_v1;
    s_mat(0,2) = abs(_v1*_v1 - _v2*_v2);
    s_mat(1,0) = _v2*_v2;
    s_mat(1,1) = 1;
    s_mat(1,2) = 1;
    s_mat(2,0) = abs(_v2*_v2 - _v1*_v1);
    s_mat(2,1) = 1;
    s_mat(2,2) = 1;
    return (c * s_mat(ego_cir_nr, obj_cir_nr));
}