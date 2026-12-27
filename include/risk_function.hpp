/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
}
*/

#pragma once
#include <cmath>
#include <iostream>
#include <vector>
#include <eigen3/Eigen/Dense>
#include <nlohmann/json.hpp>
#include <casadi/casadi.hpp>

using json = nlohmann::json;


//structs for handling parameters and dynamic data

struct parameters {
    double severity_weighting_e[4][4];
    double severity_weighting_o[4][4];
    double m_e;
    double m_o;
    double d_ce;
    double d_co;
    double R;
    double length_e;
    double width_e;
    double length_o;
    double width_o;
    int N_co;
    int N_ce;
    int N_beta;
    int Nbr_samples_dim;
    int integral_method; 
};

void load_risk_paras(parameters* values, json config);

typedef std::vector<std::vector<std::vector<int>>> L_tau;
typedef std::vector<std::vector<std::vector<double>>> L_inter;
typedef std::vector<std::vector<double>> disjoint_ints;
typedef std::vector<std::vector<int>> weighting_ints;

// Monte Carlo sampling
using namespace std;
using namespace Eigen;

double MCS_rectangle(VectorXd x_e, VectorXd x_o, VectorXd sigma_o, Vector2d dim_e, Vector2d dim_o, int N, double v_lb, double v_ub, parameters paras);
double MCS_circles(VectorXd x_e, VectorXd x_o, VectorXd sigma_o, Vector2d dim_e, Vector2d dim_o, int N, double v_lb, double v_ub, parameters paras);


// Risk funciton
class RiskFunction 
{
    public:
        //constructor
        RiskFunction(){}
        RiskFunction(int perspective, parameters* paras); 

        //global variables
        casadi::SX total_severity;
        casadi::DMDict riskfu_args;
        casadi::DMDict total_severity_args;
        casadi::Function f_stochastic_risk;
        casadi::Function f_total_severity;
        casadi::Function f_deterministic_circ_risk;
        casadi::Function f_deterministic_rect_risk;

    private:

        //functions        
        std::tuple<disjoint_ints, std::vector<std::vector<std::vector<int>>>> _intersection_perms(L_tau L_t,  L_inter L_int);
        casadi::Function _init_circ_deterministic_risk();
        casadi::Function _init_rect_deterministic_risk();
        casadi::SX _stochastic_severity_function(int ego_cir_nr, int obj_cir_nr);
        casadi::SX _deterministic_severity_function(int ego_cir_nr, int obj_cir_nr);
        void _collision_and_severity(casadi::SX* total_severity_out);
        void _collision_angle_intervals(Eigen::VectorXd* r, Eigen::VectorXd* phi);
        void _get_distances(std::vector<double>* dists_e, std::vector<double>* dists_o);
        std::vector<double> _local_vehicle_coords(std::vector<double>  ye, std::vector<double> yp);
        casadi::SX _local_vehicle_coords_SX(casadi::SX ye, casadi::SX yp);
        Eigen::VectorXd _mod_2pi(Eigen::VectorXd vec);
        Eigen::VectorXd _modified_mod(Eigen::VectorXd bound);
        Eigen::MatrixXd _DMToEigen(const casadi::DM& dm);
        casadi::Function _twoD_integral(casadi::SX* total_severity_sym);
        casadi::MX _eigenToCasadiMX(const Eigen::MatrixXd& eigen_mat);
        casadi::SX _eigenToCasadiSX(const Eigen::MatrixXd& eigen_mat);
        casadi::SX _trapezoidal_2Dintegral(casadi::SX vector);
        casadi::SX _Simpson_2Dintegral(casadi::SX vector);
        casadi::SX _transform_center(const casadi::SX& vehicle, int section, int N_sections, double length);
        casadi::SX _rectangles_intersect(const casadi::SX& y1, double length1, double width1, const casadi::SX& y2, double length2, double width2);

        //create struct instance
        parameters _paras;

        //private variables
        int _perspective;
        int _n_rows;
        int _n_cols;
        int _n_ints;
        int _n_d_ints;
        int _n_max;

        double _W_s;
        double _h_r;
        double _h_phi;
        double _beta;

        std::vector<double> _dists_e;
        std::vector<double> _dists_o;
        
        Eigen::MatrixXd _thetas;
        Eigen::MatrixXd _all_int;
        Eigen::MatrixXd _cir_nbr;

        Eigen::VectorXd _r_range;
        Eigen::VectorXd _phi_range;

        casadi::SX _y_e        = casadi::SX::sym("y_e", 3);
        casadi::SX _v_e        = casadi::SX::sym("v_e", 1); 
        casadi::SX _mu_o       = casadi::SX::sym("mu_o", 3);
        casadi::SX _mu_v_o     = casadi::SX::sym("mu_v_o", 1);
        casadi::SX _sigma_conf = casadi::SX::sym("sigma_conf", 3);
        casadi::SX _sigma_v    = casadi::SX::sym("sigma_v", 1);
        casadi::SX _v_lb       = casadi::SX::sym("v_lb", 1);
        casadi::SX _v_ub       = casadi::SX::sym("v_ub", 1);
        casadi::SX _y1         = casadi::SX::sym("y1", 3);
        casadi::SX _y2         = casadi::SX::sym("y2", 3);
        casadi::SX _v1         = casadi::SX::sym("v1", 1);
        casadi::SX _v2         = casadi::SX::sym("v2", 1);
        casadi::SX _debug_var1;
        casadi::SX _debug_var2;
};