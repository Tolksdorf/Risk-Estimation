/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{CollisionProbabilityEstimation,
  title   = {Collision Probability Estimation for Optimization-based Vehicular Motion Planning},
  author  = {Tolksdorf, Leon and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint arXiv:2505.21161} ,
  year    = {2025}
}
*/

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <bits/stdc++.h>
#include <eigen3/Eigen/Dense>
#include "include/risk_function.hpp"

using namespace std;
using namespace Eigen;
using namespace casadi;

double normrnd(double mean, double sigma, mt19937& gen) {
    normal_distribution<double> dist(mean, sigma);
    return dist(gen);
}

Matrix2d rotation_matrix(double angle) {
    Matrix2d R;
    R << cos(angle), -sin(angle),
         sin(angle),  cos(angle);
    return R;
}

MatrixXd get_rectangle_corners(Vector3d states, double length, double width) {
    MatrixXd corners(4, 2);
    Matrix2d R = rotation_matrix(states(2));

    corners.row(2) = R * Vector2d(0.5 * length, 0.5 * width);
    corners.row(3) = R * Vector2d(0.5 * length, -0.5 * width);
    corners.row(1) = R * Vector2d(-0.5 * length, 0.5 * width);
    corners.row(0) = R * Vector2d(-0.5 * length, -0.5 * width);
    corners.rowwise() += states.head<2>().transpose(); 
    MatrixXd closed_corners(5, 2);
    closed_corners << corners, corners.row(0);
    return closed_corners;
}

bool check_side(const MatrixXd& rect1, const MatrixXd& rect2, Vector2d edgeNormal, Vector2d edgePoint) {
    VectorXd projections1 = (rect1.rowwise() - edgePoint.transpose()) * edgeNormal;
    VectorXd projections2 = (rect2.rowwise() - edgePoint.transpose()) * edgeNormal;

    return !(projections1.minCoeff() > projections2.maxCoeff() || projections1.maxCoeff() < projections2.minCoeff());
}

bool RectIntersect(const MatrixXd& rect1, const MatrixXd& rect2) {
    for (int j = 0; j < 4; ++j) {
        Vector2d edge = rect1.row((j + 1) % 4) - rect1.row(j);
        Vector2d edgeNormal(-edge.y(), edge.x());  //perpendicular vector

        if (!check_side(rect1, rect2, edgeNormal, rect1.row(j).transpose())) return false;
    }
    for (int j = 0; j < 4; ++j) {
        Vector2d edge = rect2.row((j + 1) % 4) - rect2.row(j);
        Vector2d edgeNormal(-edge.y(), edge.x());

        if (!check_side(rect1, rect2, edgeNormal, rect2.row(j).transpose())) return false;
    }
    return true;
}

bool rect_intersect(Vector3d y_e, Vector3d y_o, double length_e, double width_e, double length_o, double width_o) {
    MatrixXd rect_e = get_rectangle_corners(y_e, length_e, width_e);
    MatrixXd rect_o = get_rectangle_corners(y_o, length_o, width_o);
    return RectIntersect(rect_e, rect_o);
}

Vector3d transform_center(const Vector3d& vehicle, int section, int N_sections, double length)
{
    double x = vehicle[0];
    double y = vehicle[1];
    double theta = vehicle[2];
    double sub_len = length / N_sections;

    //center of the subsection in the vehicle coordinate system
    double local_x = -length / 2.0 + (section + 0.5) * sub_len;
    double local_y = 0.0;

    //transform into global coordinates
    double global_x = x + cos(theta) * local_x - sin(theta) * local_y;
    double global_y = y + sin(theta) * local_x + cos(theta) * local_y;

    return Vector3d(global_x, global_y, theta);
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

double MCS_rectangle(VectorXd x_e, VectorXd x_o, VectorXd sigma_o, Vector2d dim_e, Vector2d dim_o, int N_samples, double v_lb, double v_ub, parameters paras) {
    double c1, c2, c3, I_1, I_2, v_e, sub_len_e, sub_len_o, sub_wid_e, sub_wid_o, mu_v_o, sigma_v, risk = 0;
    VectorXd rnd_x_o = VectorXd::Zero(4);
    Vector3d y_o, y_e, y_e_sub, y_o_sub;
    MatrixXd s_mat = MatrixXd::Zero(3,  3);
    random_device rd;
    mt19937 gen(rd());

    //calculate vehicular sections, i.e., sub-rectangles. The number of sub-rectangles is given by the number of circles for the circular approximation and is assumed to be arranged along one axis
    sub_len_e = dim_e[0] / paras.N_ce;
    sub_wid_e = dim_e[1];
    sub_len_o = dim_o[0] / paras.N_co;
    sub_wid_o = dim_o[1];
    
    //we've got an analytic solution for the severity function in the object velocity variable. So, there is no need for Monte Carlo sampling in the object's velocity. 
    y_e = {x_e[0], x_e[1], x_e[2]};
    v_e = x_e[3];   
    mu_v_o = x_o(3);
    sigma_v = sigma_o(3);
    c2 = -mu_v_o / sigma_v;
    c3 = 1.0 / sigma_v;
    I_1 = pow(v_e, 2) / 2.0 * (erf((v_ub - mu_v_o)/ sqrt(2)) - erf((v_lb - mu_v_o)/ sqrt(2)));
    I_2 = 1.0 / (sigma_v * pow(c3, 3)) * (
        (pow(c2, 2) + 1.0) / 2.0 * (erf((c2 + c3 * v_ub)/ sqrt(2)) - erf((c2 + c3 * v_lb)/ sqrt(2))) +
        1 / sqrt(2 * M_PI) * ((c2 - c3 * v_ub) * exp(-0.5 * pow((c2 + c3 * v_ub), 2)) - (c2 - c3 * v_lb) * exp(-0.5 * pow((c2 + c3 * v_lb), 2))));   
    s_mat(0,0) = I_1 + I_2;
    s_mat(0,1) = I_1;
    s_mat(0,2) = abs(I_1 - I_2);
    s_mat(1,0) = I_2;
    s_mat(1,1) = 1;
    s_mat(1,2) = 1;
    s_mat(2,0) = abs(I_2 - I_1);
    s_mat(2,1) = 1;
    s_mat(2,2) = 1; 

    //check each rectangular section pair and average if multiple collisions are present
    for (int j = 0; j < N_samples; ++j){
        rnd_x_o(0) = normrnd(x_o(0), sigma_o(0), gen);
        rnd_x_o(1) = normrnd(x_o(1), sigma_o(1), gen);
        rnd_x_o(2) = normrnd(x_o(2), sigma_o(2), gen);
        y_o = Vector3d(rnd_x_o[0], rnd_x_o[1], rnd_x_o[2]);
        double rect_risk = 0;
        int rect_coll_count = 0;
        
        for (int sec_e = 0; sec_e < paras.N_ce; ++sec_e){
            y_e_sub = transform_center(y_e, paras.N_ce - sec_e - 1, paras.N_ce, dim_e[0]);
            for (int sec_o = 0; sec_o < paras.N_co; ++sec_o){
                y_o_sub = transform_center(y_o, paras.N_co - sec_o - 1, paras.N_co, dim_o[0]);
                if (rect_intersect(y_e_sub, y_o_sub, sub_len_e, sub_wid_e, sub_len_o, sub_wid_o)){
                    c1 = paras.severity_weighting_e[sec_e][sec_o] * paras.m_e * paras.m_o/(2.0* (paras.m_e + paras.m_o));
                    rect_coll_count++;
                    rect_risk += c1* s_mat(sec_e, sec_o);
                }
            }

        }
        if (rect_coll_count > 0){
            risk += 1.0/(static_cast<double>(rect_coll_count)) * rect_risk;
        }

    }
    risk /= static_cast<double>(N_samples); //multiply by the number of ego sections, otherwise over-counting happens
    return risk;
}

double MCS_circles(VectorXd x_e, VectorXd x_o, VectorXd sigma_o, Vector2d dim_e, Vector2d dim_o, int N_samples, double v_lb, double v_ub, parameters paras) {
    double c1, c2, c3, I_1, I_2, v_e, u_v_o, sigma_v, mu_v_o, xe, ye, xo, yo, dist, L_cir_e, L_cir_o, risk = 0;
    VectorXd rnd_x_o = VectorXd::Zero(4);
    Vector3d y_o, y_e, y_e_cir, y_o_cir;
    MatrixXd s_mat = MatrixXd::Zero(3,  3);
    random_device rd;
    mt19937 gen(rd());
    vector<double> dists_e, dists_o;

    dists_e = symmetric_dists(paras.N_ce, paras.d_ce);
    dists_o = symmetric_dists(paras.N_co, paras.d_co);

    //we've got an analytic solution for the severity function in the object velocity variable. So, there is no need for Monte Carlo sampling in the object's velocity. 
    y_e = {x_e[0], x_e[1], x_e[2]};
    v_e = x_e[3];   
    mu_v_o = x_o(3);
    sigma_v = sigma_o(3);
    c2 = -mu_v_o / sigma_v;
    c3 = 1.0 / sigma_v;
    I_1 = pow(v_e, 2) / 2.0 * (erf((v_ub - mu_v_o)/ sqrt(2)) - erf((v_lb - mu_v_o)/ sqrt(2)));
    I_2 = 1.0 / (sigma_v * pow(c3, 3)) * (
        (pow(c2, 2) + 1.0) / 2.0 * (erf((c2 + c3 * v_ub)/ sqrt(2)) - erf((c2 + c3 * v_lb)/ sqrt(2))) +
        1 / sqrt(2 * M_PI) * ((c2 - c3 * v_ub) * exp(-0.5 * pow((c2 + c3 * v_ub), 2)) - (c2 - c3 * v_lb) * exp(-0.5 * pow((c2 + c3 * v_lb), 2)))); 
    s_mat(0,0) = I_1 + I_2;
    s_mat(0,1) = I_1;
    s_mat(0,2) = abs(I_1 - I_2);
    s_mat(1,0) = I_2;
    s_mat(1,1) = 1;
    s_mat(1,2) = 1;
    s_mat(2,0) = abs(I_2 - I_1);
    s_mat(2,1) = 1;
    s_mat(2,2) = 1; 
    
    //check each circle-to-circle pair and average if multiple collisions are present
    for (int j = 0; j < N_samples; ++j){
        rnd_x_o(0) = normrnd(x_o(0), sigma_o(0), gen);
        rnd_x_o(1) = normrnd(x_o(1), sigma_o(1), gen);
        rnd_x_o(2) = normrnd(x_o(2), sigma_o(2), gen);
        y_o = Vector3d(rnd_x_o[0], rnd_x_o[1], rnd_x_o[2]);
        double cir_risk = 0;
        int cir_coll_count = 0;

        for (int sec_e = 0; sec_e < paras.N_ce; ++sec_e){
            int sub_rect_coll_count = 0;
            L_cir_e = dists_e[paras.N_ce - sec_e - 1];
            xe = y_e(0) + L_cir_e * cos(y_e(2));
            ye = y_e(1) + L_cir_e * sin(y_e(2));
            for (int sec_o = 0; sec_o < paras.N_co; ++sec_o){
                L_cir_o = dists_o[paras.N_co - sec_o - 1]; 
                xo = rnd_x_o(0) + L_cir_o * cos(rnd_x_o(2));
                yo = rnd_x_o(1) + L_cir_o * sin(rnd_x_o(2));
                dist = sqrt(pow((xe - xo), 2) + pow((ye - yo), 2));
                if (dist <= paras.R){
                    c1 = paras.severity_weighting_e[sec_e][sec_o] * paras.m_e * paras.m_o/(2.0* (paras.m_e + paras.m_o));
                    cir_coll_count++;
                    cir_risk += c1 * s_mat(sec_e, sec_o); 
                    // cout << "sec_e: " << sec_e << ", sec_o: " << sec_o << ", W_S: " << paras.severity_weighting_e[sec_e][sec_o]  << endl;
                }
            }

        }
        if (cir_coll_count > 0){
            risk += 1.0/(static_cast<double>(cir_coll_count)) * cir_risk;
            // cout << "risk: " << 1.0/(static_cast<double>(cir_coll_count)) * cir_risk<< ", cir_coll_count: " << cir_coll_count << endl;
        }

    }
    risk /= static_cast<double>(N_samples); 
    return risk;
}