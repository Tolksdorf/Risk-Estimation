/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
}
*/

#include <iostream>
#include <cmath>
#include <vector>
#include <utility>
#include <eigen3/Eigen/Dense>
#include <eigen3/unsupported/Eigen/SpecialFunctions>
#include <casadi/casadi.hpp>
#include "include/risk_function.hpp"

#define DEBUG 0

using namespace std;
using namespace Eigen;
using namespace casadi;

//
// MARK: RiskFunction

RiskFunction::RiskFunction(int perspective, parameters* paras){
    //constructor
    if (perspective != 0 && perspective != 1){
        throw invalid_argument("Invalid risk perspective selected. Set either perspective = 0 for egoistic risk perspective or perspectove = 1 for altruistic risk perspective.");
    }
    _paras = *paras;
    _n_rows = _paras.Nbr_samples_dim * _paras.Nbr_samples_dim;
    _perspective = perspective;
    
    //determine twice the number of collision angle intervals
    _n_cols = 2 * _paras.N_ce * _paras.N_co;
    _n_ints = _n_cols/2;
    _n_max = (_n_ints - 1) * (_n_ints) + 1; 

    //determine the individual circle centers along the respective x-axis
    _get_distances(&_dists_e, &_dists_o);

    //initialize the integration ranges
    double r_lb = 0;
    double r_ub = _paras.R + _paras.d_co/2 * (_paras.N_co - 1) + _paras.d_ce/2 * (_paras.N_ce - 1); 

    double phi_lb = 0;
    double phi_ub = 2 * M_PI;

    VectorXd segment = VectorXd::Ones(_paras.Nbr_samples_dim);
    VectorXd r_single_range   = VectorXd::LinSpaced(_paras.Nbr_samples_dim, r_lb, r_ub);
    VectorXd phi_single_range = VectorXd::LinSpaced(_paras.Nbr_samples_dim, phi_lb, phi_ub);
    VectorXd test_r_range, d_r;

    _r_range   = VectorXd::Zero(_n_rows);
    _phi_range = VectorXd::Zero(_n_rows);
    _h_r   = r_single_range(1) - r_single_range(0);
    _h_phi = phi_single_range(1) - phi_single_range(0);

    for (int k = 0; k < _paras.Nbr_samples_dim; k++){
        _r_range.segment(k*_paras.Nbr_samples_dim, _paras.Nbr_samples_dim) << r_single_range;
        _phi_range.segment(k*_paras.Nbr_samples_dim, _paras.Nbr_samples_dim) <<  segment *  phi_single_range(k);
    }
    
    //get collision angle intervals
    _collision_angle_intervals(&_r_range, &_phi_range);
    //perform calculation
    _collision_and_severity(&total_severity);	

    f_total_severity   = Function("total_severity_funciton", {_v_e, _mu_v_o, _sigma_v, _v_lb, _v_ub}, 
                                         {total_severity}, {"_v_e", "_mu_v_o", "_sigma_v", "_v_lb", "_v_ub"}, {"total_severity"});
    f_stochastic_risk    = _twoD_integral(&total_severity);
    f_deterministic_circ_risk = _init_circ_deterministic_risk();
    f_deterministic_rect_risk = _init_rect_deterministic_risk();

}

//
// MARK: _twoD_integral

casadi::Function RiskFunction::_twoD_integral(SX* total_severity_sym){
    
    //symbolic inputs
    SX risk_vector = SX::zeros(_n_rows, 1);
    SX sigma_x = _sigma_conf(0);
    SX sigma_y = _sigma_conf(1);
    SX sigma_t = _sigma_conf(2);

    SX sqrt2_sigma_t = sqrt(2) * sigma_t;
    double two_pi = 2 * M_PI;

    SX local_mu = _local_vehicle_coords_SX(_y_e, _mu_o);
    SX d_mu = sqrt(pow(local_mu(0), 2) + pow(local_mu(1), 2));
    SX theta_mu = fmod(fmod(local_mu(2), two_pi) + two_pi, two_pi);
    SX phi_mu = fmod(atan2(local_mu(1), local_mu(0)) + two_pi, two_pi);
    SX p_theta = SX::zeros(_n_rows, _n_d_ints);
    SX risk_theta = SX::zeros(_n_rows, _n_d_ints);
    int count = 0;
    SX thetas = _eigenToCasadiSX(_thetas);

    for (int n_pr = 0; n_pr < _n_d_ints; n_pr++) {
        for (int beta = -static_cast<int>(_paras.N_beta); beta < static_cast<int>(_paras.N_beta) + 1; beta++) {
            SX term1 = (thetas(Slice(), count + 1) - theta_mu + beta * two_pi) / sqrt2_sigma_t;
            SX term2 = (thetas(Slice(), count    ) - theta_mu + beta * two_pi) / sqrt2_sigma_t;
            p_theta(Slice(), n_pr) += erf(term1) - erf(term2);
        }
        risk_theta(Slice(), n_pr) = p_theta(Slice(), n_pr) * (*total_severity_sym)(Slice(), n_pr);
        count += 2;
    }
    // _debug_var2 = (*total_severity_sym);

    VectorXd cos_phi = _phi_range.array().cos();
    VectorXd sin_phi = _phi_range.array().sin();
    
    SX cos_phi_cas = _eigenToCasadiSX(cos_phi);
    SX sin_phi_cas = _eigenToCasadiSX(sin_phi);
    SX r_cas = _eigenToCasadiSX(_r_range);
    SX cos_phi_mu = cos(phi_mu);
    SX sin_phi_mu = sin(phi_mu);

    SX p_c1_c2 = r_cas * exp(-0.5 * ((pow(r_cas * cos_phi_cas - d_mu * cos_phi_mu, 2) / pow(sigma_x, 2)) +
                                     (pow(r_cas * sin_phi_cas - d_mu * sin_phi_mu, 2) / pow(sigma_y, 2))));
    
    risk_vector = p_c1_c2 * sum2(risk_theta);
    // _debug_var1 = p_theta;
    SX stochastic_risk;
    if (_paras.integral_method == 1){
        stochastic_risk = _trapezoidal_2Dintegral(risk_vector);
    } else if (_paras.integral_method == 2) {
        stochastic_risk = _Simpson_2Dintegral(risk_vector);
    } else{
        throw runtime_error("Unexpected failure");
    }

    stochastic_risk *= 1/(4 * M_PI * sigma_x * sigma_y);
    stochastic_risk = cse(stochastic_risk); 

    return Function("risk_function_out", {_y_e, _v_e, _mu_o, _mu_v_o, _sigma_conf, _sigma_v, _v_lb, _v_ub}, {stochastic_risk, _debug_var1, _debug_var2}, 
                                         {"_y_e", "_v_e", "_mu_o", "_mu_v_o", "_sigma_conf", "_sigma_v", "_v_lb", "_v_ub"}, {"stochastic_risk", "_debug_var1", "_debug_var2"});

}

//
// MARK: _init_circ_deterministic_risk

Function RiskFunction::_init_circ_deterministic_risk(){

    //circle-wise collision check
    double L_cir_e, L_cir_o;
    SX xe, ye, xo, yo, dist, max_severity, deterministic_risk, coll_count = 0;
    SX risks = SX::zeros(_paras.N_ce, _paras.N_co);
    SX local_y2 =  _local_vehicle_coords_SX(_y1, _y2);

    for (int i_e = 0; i_e < _paras.N_ce; ++i_e) { //for each ego circle
        L_cir_e = _dists_e[_paras.N_ce - i_e - 1];
        xe = _y1(0) + L_cir_e * cos(_y1(2));
        ye = _y1(1) + L_cir_e * sin(_y1(2));
        for (int i_o = 0; i_o < _paras.N_co; ++i_o) { //for each object circle
            L_cir_o = _dists_o[_paras.N_co - i_o - 1]; 
            xo = _y2(0) + L_cir_o * cos(_y2(2));
            yo = _y2(1) + L_cir_o * sin(_y2(2));
            dist = sqrt(pow((xe - xo), 2) + pow((ye - yo), 2));
            if (_perspective == 0) {_W_s = _paras.severity_weighting_e[i_e][i_o];}
            else if (_perspective == 1){_W_s = _paras.severity_weighting_o[i_e][i_o];}
            risks(i_e, i_o) = if_else(dist <= _paras.R, _deterministic_severity_function(i_e, i_o), 0);
            coll_count += if_else(dist <= _paras.R, 1, 0);
        }
    }
    deterministic_risk = if_else(coll_count > 0, 1.0/coll_count * sum(risks), 0);  //average by number of collisions and avoid deviding by 0
    max_severity = mmax(risks);
    return Function("deterministic_circ_risk_function", {_y1, _v1, _y2, _v2}, {deterministic_risk, max_severity, _debug_var1, _debug_var2}, {"y1", "v1", "y2", "v2"}, {"deterministic_circ_risk", "max_severity", "_debug_var1", "_debug_var2"});
}

//
// MARK: _init_rect_deterministic_risk

Function RiskFunction::_init_rect_deterministic_risk(){

    //circle-wise collision check
    double sub_len_e, sub_len_o, sub_wid_e, sub_wid_o;
    SX y_e_sub, y_o_sub, max_severity, coll, deterministic_risk, coll_count = 0;
    SX risks = SX::zeros(_paras.N_ce, _paras.N_co);
    sub_len_e = _paras.length_e / _paras.N_ce;
    sub_wid_e = _paras.width_e;
    sub_len_o = _paras.length_o / _paras.N_co;
    sub_wid_o = _paras.width_o;

    for (int i_e = 0; i_e < _paras.N_ce; ++i_e) { //for each ego circle
        y_e_sub = _transform_center(_y1, _paras.N_ce - i_e - 1, _paras.N_ce, _paras.length_e);
        for (int i_o = 0; i_o < _paras.N_co; ++i_o) { //for each object circle
            y_o_sub = _transform_center(_y2, _paras.N_co - i_o - 1, _paras.N_co, _paras.length_o);
            coll = _rectangles_intersect(y_e_sub, sub_len_e, sub_wid_e, y_o_sub, sub_len_o, sub_wid_o);
            if (_perspective == 0) {_W_s = _paras.severity_weighting_e[i_e][i_o];}
            else if (_perspective == 1){_W_s = _paras.severity_weighting_o[i_e][i_o];}
            risks(i_e, i_o) = coll*_deterministic_severity_function(i_e, i_o);
            coll_count += coll;
        }
    }
    deterministic_risk = if_else(coll_count > 0, 1.0/coll_count * sum(risks), 0);  //average by number of collisions and avoid deviding by 0
    max_severity = mmax(risks);
    return Function("deterministic_rect_risk_function", {_y1, _v1, _y2, _v2}, {deterministic_risk, max_severity, _debug_var1, _debug_var2}, {"y1", "v1", "y2", "v2"}, {"deterministic_rect_risk", "max_severity", "_debug_var1", "_debug_var2"});
}

//
// MARK: _collision_angle_intervals


void RiskFunction::_collision_angle_intervals(VectorXd* r, VectorXd* phi){

    VectorXd r_d, theta_lb1, theta_ub1, theta_lb2, theta_ub2, theta_coll, theta_1, theta_2;
    double L_cir_e, L_cir_o, r_abriss;
    int n_it, cir_o_r, cir_o_f, counter = 0;
    _all_int = MatrixXd::Zero(_n_rows, _n_cols);
    _cir_nbr = MatrixXd::Zero(1, _n_cols);
    VectorXd x_o = (*r).array() * (*phi).array().cos();
    VectorXd y_o = (*r).array() * (*phi).array().sin();
    VectorXd phi_d(x_o.size());

    if (_paras.N_co % 2 == 0) {
        n_it = _paras.N_co/2;
    } else {
        n_it = (_paras.N_co + 1)/2;
    }
    #if DEBUG
        cout << "_dists_e: " << _dists_e << endl;
        cout << "_dists_o: " << _dists_o << endl;
        cout<< "_dists_e.size() *  n_it/(4*_paras.N_ce): " << _dists_e.size() *  n_it/(4*_paras.N_ce) << endl;
    #endif
    for (int i_e = 0; i_e < _dists_e.size(); ++i_e) {
        L_cir_e = _dists_e[_paras.N_ce - i_e - 1];
        r_d = ((x_o.array() - L_cir_e).pow(2) + y_o.array().pow(2)).sqrt();

        for (int i = 0; i < x_o.size(); ++i) {
            phi_d(i) = atan2(y_o(i), x_o(i) - L_cir_e);             // atan2(y_o, x_o - L_cir_e) Eigen does not support atan2
            phi_d(i) = fmod(phi_d(i) + 2 * M_PI, 2 * M_PI);         // Modulo 2 * M_PI, + 2 * M_PI to avoid negative numbers
        }

        cir_o_r = _paras.N_co;
        cir_o_f = 1;
        #if DEBUG
            cout << "L_cir_e: " << L_cir_e << endl;
        #endif
        for (int i_o = 0; i_o < n_it; ++i_o) {
            L_cir_o = _dists_o[_paras.N_co - i_o - 1];
            #if DEBUG
                cout << "L_cir_o: " << L_cir_o << endl;
            #endif
            if (L_cir_o == 0) {
                theta_lb1 = VectorXd::Zero(_n_rows);
                theta_ub1 = VectorXd::Constant(_n_rows, 2 * M_PI);
                theta_ub1 = (r_d.array() > _paras.R).select(0, theta_ub1.array());

                theta_lb2 = theta_lb1;
                theta_ub2 = theta_ub1;
            }
            else {
                r_abriss = _paras.R + L_cir_o;
                theta_coll = ((L_cir_o * L_cir_o + r_d.array().square() - _paras.R * _paras.R) / (2 * L_cir_o * r_d.array())).acos();
                theta_coll = (r_d.array() >= r_abriss).select(0, theta_coll.array());
                
                theta_1 = phi_d.array() + M_PI - theta_coll.array();
                theta_2 = phi_d.array() + M_PI + theta_coll.array();

                if (_paras.R >= L_cir_o) {
                    theta_1 = (r_d.array() <= _paras.R - L_cir_o).select(0, theta_1.array());
                    theta_2 = (r_d.array() <= _paras.R - L_cir_o).select(2 * M_PI, theta_2.array());
                }
                else {
                    theta_1 = (r_d.array() <= L_cir_o - _paras.R).select(0, theta_1.array());
                    theta_2 = (r_d.array() <= L_cir_o - _paras.R).select(0, theta_2.array());
                }
                
                
                theta_lb1 = theta_1;
                theta_ub1 = theta_2;
                theta_lb2 = theta_lb1.array() + M_PI;
                theta_ub2 = theta_ub1.array() + M_PI;
                
            }
            if (cir_o_f == cir_o_r){
                _all_int.block(0, counter, _n_rows, 2) << theta_lb1, theta_ub1;
                _cir_nbr.block(0, counter, 1, 2) << i_e + 1, cir_o_f;
                #if DEBUG
                    cout << "counter: " << counter << endl;
                    cout << "ego_cir: " << i_e + 1 << ", obj_cir_f: " << cir_o_f << endl;
                #endif
                counter += 2;
            } else{
                _all_int.block(0, counter, _n_rows, 4) << theta_lb1, theta_ub1, theta_lb2, theta_ub2;
                _cir_nbr.block(0, counter, 1, 4) << i_e + 1, cir_o_f, i_e + 1, cir_o_r;
                #if DEBUG
                    cout << "counter: " << counter << endl;
                    cout << "ego_cir: " << i_e + 1 << ", obj_cir_f: " << cir_o_f << ", obj_cir_r: " << cir_o_r << endl;
                #endif
                counter += 4;
            }
            #if DEBUG
                cout << "_all_int: \n" << _all_int << endl;
                cout << "_cir_nbr: " << _cir_nbr << endl;
            #endif
            cir_o_r--;
            cir_o_f++;
        }
        
    }

}

//
// MARK: _collision_and_severity

// void RiskFunction::_collision_and_severity(SX* total_severity_out) {
//     //assign severities
//     SX severities_SX(_n_rows, _n_ints);
//     MatrixXd interval;
//     MatrixXd all_int_sorted = _all_int;
//     vector<vector<double>> disjoint_ints_mat(_n_rows);
//     int obj_cir_nr, ego_cir_nr, q = 1;
//     for (int int_nr = 0; int_nr < _n_cols; int_nr += 2) {
//         ego_cir_nr = _cir_nbr(0, int_nr) - 1; //-1 to correct for indexing
//         obj_cir_nr = _cir_nbr(0, int_nr + 1) - 1;
//         if (_perspective == 0) {_W_s = _paras.severity_weighting_e[ego_cir_nr][obj_cir_nr];}
//         else if (_perspective == 1){_W_s = _paras.severity_weighting_o[ego_cir_nr][obj_cir_nr];}
//         interval = all_int_sorted.block(0, int_nr, _n_rows, 2);
//         severities_SX(Slice(), q - 1) = _stochastic_severity_function(ego_cir_nr, obj_cir_nr);

//         if (int_nr + 2 > _n_cols) {
//             break;
//         }
//         q++;
//     }
//     // _debug_var1 = severities_SX;
//     //sort intervals
//     MatrixXd int_sizes = MatrixXd::Zero(_n_rows, _n_cols * 0.5);
//     MatrixXd TwoPiRow  = MatrixXd::Zero(_n_rows, _n_cols);
//     TwoPiRow.col(1)    = VectorXd::Constant(_n_rows, 2.0 * M_PI);
//     L_tau L_t(_n_ints, vector<vector<int>>(_n_max));
//     L_inter L_int(_n_ints, vector<vector<double>>(_n_max));
//     disjoint_ints d_ints;
//     vector<vector<vector<int>>> idx_in_disjoint;
//     vector<int> idx;
//     int zahl = 0;
//     int N_disjoint_ints = 0, N_d, tau, pos;
//     vector<int> cols;
//     double size_int_i;
//     SX inter_sev;
//     SX avg_severities = SX::zeros(_n_rows, _n_max*2);
//     // cout << "_cir_nbr: " << _cir_nbr << endl;
//     // cout << "all_int_sorted: " << all_int_sorted << endl;
//     for (int p = 0; p < _n_ints; p++){
//         L_t[0][p] = {int(_cir_nbr(zahl)), int(_cir_nbr(zahl + 1))};
//         //corresponding column
//         cols.push_back(zahl);
//         zahl +=2;
//     }
//     for (int k = 0; k < _n_rows; k++) {
//         zahl = 0;
//         for (int p = 0; p < 0.5*_n_cols; p++){
//             L_int[0][p] = {all_int_sorted(k, zahl), all_int_sorted(k, zahl+1)};
//             zahl +=2;
//         }
//         cout << "L_int: " << L_int << endl;
//         cout << "L_t: " << L_t << endl;
//         tie(d_ints, idx_in_disjoint) = _intersection_perms(L_t, L_int);
//         cout << "d_ints: " << d_ints << ", d_ints.size(): " << d_ints.size() << endl;
//         cout << "idx_in_disjoint: " << idx_in_disjoint << endl;
//         N_d = 0;
//         break;
//         for (int ii = 0; ii < d_ints.size(); ii++){
//             inter_sev = 0.0;
//             N_d +=1;
//             disjoint_ints_mat[k].push_back(d_ints[ii][0]); //copying the disjoint ints into another variable for later use (better data formatting)
//             disjoint_ints_mat[k].push_back(d_ints[ii][1]);
//             tau = idx_in_disjoint[ii].size(); //grab the intersection index, i.e., the number of intervals within a disjoint interval
//             // cout << "disjoint_ints_mat: " << disjoint_ints_mat << endl;
//             for (int nn = 0; nn < tau; nn++){ 
//                 idx = idx_in_disjoint[ii][nn]; //grab idx from indices in disjoint
//                 pos = 0;
//                 for (int cir = 0; cir < 2*_n_ints; cir = cir + 2) { //check where idx is in _cir_nbr, to find right column in severities_SX
//                     if (idx[0] == _cir_nbr(cir) && idx[1] == _cir_nbr(cir + 1)){
//                         break;
//                     }
//                     pos++;
                    
//                 }
//                 // cout << "tau: " << tau << endl;
//                 inter_sev += 1.0/static_cast<double>(tau) * severities_SX(k, pos);
                
//             }
//             // cout << "inter_sev: " << inter_sev << ", _n_max: " << _n_max << ", ii: " << ii << endl;
//             avg_severities(k, ii) = inter_sev;
//             // cout << "avg_severities: " << avg_severities << endl;

//         }
//         if (N_disjoint_ints < N_d){
//             N_disjoint_ints = N_d; //counts to the largest number of ints
//         }
        
//     }
//     _n_d_ints = N_disjoint_ints;
//     MatrixXd disjoint_ints_out = MatrixXd::Zero(_n_rows, 2*N_disjoint_ints);
//     int zz;

//     for (int row = 0; row < _n_rows; row++){
//         for (int col = 0; col < 2*N_disjoint_ints; col++){
//             if (col < disjoint_ints_mat[row].size()){
//                 disjoint_ints_out(row, col) = disjoint_ints_mat[row][col];
//             }
//             else{
//                 break;
//             }
//         }
//     }
//     //output
//     _thetas             = disjoint_ints_out;
//     *total_severity_out = avg_severities;
// }

