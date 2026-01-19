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
#include <utility>
#include <iostream>
#include "include/risk_function.hpp"
#include <cmath>
#define DEBUG 0

using namespace Eigen;
using namespace casadi;
using namespace std;

struct inter_out {
    vector<bool> inter;
    bool doubleinter;
    vector<double> joint2;
    vector<double> joint;
    vector<double> disjoint1;
    vector<double> disjoint2;
};

struct remainder_out {
    disjoint_ints d_ints;
    weighting_ints w_ints;
    int k;
    vector<vector<double>> int_list;
    vector<vector<int>> w_list;
};

double modified_mod_2pi(double x) {
    double two_pi = 2.0 * M_PI;
    double result = fmod(x, two_pi);
    if (result == 0.0 && x >= two_pi)
        return two_pi;
    if (result < 0.0)
        result += two_pi;
    return result;
};

inter_out intersection(vector<double> int1, vector<double> int2, inter_out out){
    vector<bool> inter = {false, false, false};
    bool doubleinter = false;
    vector<double> joint = {0, 0};
    vector<double> joint2 = {0, 0}; //only used when a double intersection appears
    vector<double> disjoint1 = {0, 0};
    vector<double> disjoint2= {0, 0};
    double m_lb1 = modified_mod_2pi(int1[0]);
    double m_ub1 = modified_mod_2pi(int1[1]);
    double m_lb2 = modified_mod_2pi(int2[0]);
    double m_ub2 = modified_mod_2pi(int2[1]);
    bool _debug_test = false;
    if (int2[1] > 12.5 || int1[1] > 12.5){
        _debug_test = true;
    }
    #if DEBUG
        cout << "int1: " << int1 << endl;
        cout << "int2: " << int2 << endl;
        cout << "m_int1: [" << m_lb1 << ", " << m_ub1 << "]" << endl;
        cout << "m_int2: [" << m_lb2 << ", " << m_ub2 << "]" << endl;
    #endif

    //check if any interval wraps around
    bool logic_wrap_int1 = false, logic_wrap_int2 = false;
    if (m_lb1 > m_ub1){
        logic_wrap_int1 = true;
    }
    if (m_lb2 > m_ub2){
        logic_wrap_int2 = true;
    }

    double size_int1 = std::abs(m_ub1 - m_lb1);
    double size_int2 = std::abs(m_ub2 - m_lb2);
    bool logic_I1eqI2 = false, logic_I1contI2 = false, logic_I1doubleoverlapI2 = false, logic_I2doubleoverlapI1 = false, logic_I2contI1 = false, logic_I1overlapI2 = false, logic_I2overlapI1 = false, logic_I1greater0 = true, logic_I2greater0 = true;
        

    //check if either interval is zero in size
    if (size_int1 <= 0.00001 && size_int2 > 0.00001){
        logic_I1greater0 = false;
        logic_I2greater0 = true;
        joint = {0, 0};
        inter[0] = false;
        #if DEBUG 
            cout << "logic1" << endl;
        #endif
    }
    else if (size_int2 <= 0.00001 && size_int1 > 0.00001){
        logic_I1greater0 = true;
        logic_I2greater0 = false;
        joint = {0, 0};
        inter[0] = false;
        #if DEBUG 
            cout << "logic2" << endl;
        #endif
    } else if (size_int1 <= 0.00001 && size_int2 <= 0.00001){
        logic_I1greater0 = false;
        logic_I2greater0 = false;
        joint = {0, 0};
        inter[0] = false;
        #if DEBUG 
            cout << "logic3" << endl;
        #endif
    }
    else if (m_lb1 == m_lb2 && m_ub1 == m_ub2){
        logic_I1eqI2 = true;
        joint = int1;
        inter[0]  = true;
        #if DEBUG 
            cout << "logic4" << endl;
        #endif
    }
    else if (size_int1 >= 2.0*M_PI){
        logic_I1contI2 = true;
        joint = int2;
        inter[0]  = true;
        if (logic_wrap_int2 == false){
            disjoint1 = {0, m_lb2};
            disjoint2 = {m_ub2, 2.0*M_PI};
        } else {
            disjoint1 = {m_ub2, m_lb2};
            disjoint2 = {0, 0};
        }
        #if DEBUG 
            cout << "logic5" << endl;
        #endif
    }//check if intervals are full range
    else if (size_int2 >= 2.0*M_PI){
        logic_I2contI1 = true;
        joint = int1;
        inter[0]  = true;
        if (logic_wrap_int1 == false){
        disjoint1 = {0, m_lb1};
        disjoint2 = {m_ub1, 2.0*M_PI};
        } else {
            disjoint1 = {m_ub1, m_lb1};
            disjoint2 = {0, 0};
        }  
        #if DEBUG 
            cout << "logic6" << endl;
        #endif
    }//check containment, check non-wrapping
    else if (m_lb1 <= m_lb2 && m_ub1 >= m_ub2 && logic_wrap_int1 == false && logic_wrap_int2 == false) {
        logic_I1contI2 = true;
        inter[0] = true;
        joint = int2;
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic6" << endl;
        #endif
    } else if (m_lb2 <= m_lb1 && m_ub2 >= m_ub1 && logic_wrap_int1 == false && logic_wrap_int2 == false){
        logic_I2contI1 = true;
        inter[0] = true;
        joint = int1;
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic7" << endl;
        #endif
    }//check for int1 wrapping
    else if (m_ub1 <= m_ub2 && m_lb1 <= m_lb2 && logic_wrap_int1 == true && logic_wrap_int2 == false){
        logic_I1contI2 = true;
        inter[0] = 1;
        joint = int2;
        disjoint1 = {m_ub2, m_ub1};
        disjoint2 = {m_lb1, m_lb2};
        #if DEBUG 
            cout << "logic8" << endl;
        #endif
    } else if (m_ub1 >= m_ub2 && m_lb1 >= m_lb2 && logic_wrap_int1 == true && logic_wrap_int2 == false){
        logic_I1contI2 = true;
        inter[0] = 1;
        joint = int2;
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic9" << endl;
        #endif
    }//check for int2 wrapping
    else if (m_lb1 >= m_lb2 && m_ub1 >= m_ub2 && logic_wrap_int1 == false && logic_wrap_int2 == true){
        logic_I2contI1 = true;
        inter[0] = 1;
        joint = int1;
        disjoint1 = {m_ub1, m_ub2};
        disjoint2 = {m_lb2, m_lb1};
        #if DEBUG 
            cout << "logic10" << endl;
        #endif
    } else if (m_lb1 <= m_lb2 && m_ub1 <= m_ub2 && logic_wrap_int1 == false && logic_wrap_int2 == true) {
        logic_I2contI1 = true;
        inter[0] = 1;
        joint = int1;
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic11" << endl;
        #endif
    }//check for int1 and int2 wrapping
    else if (m_lb1 <= m_lb2 && m_ub1 >= m_ub2 && logic_wrap_int1 == true && logic_wrap_int2 == true){
        logic_I1contI2 = true;
        inter[0] = 1;
        joint = int2;
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic12" << endl;
        #endif
    } else if (m_lb2 <= m_lb1 && m_ub2 >= m_ub1 && logic_wrap_int1 == true && logic_wrap_int2 == true){;
        logic_I2contI1 = true;
        inter[0] = 1;
        joint = int1;
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic13" << endl;
        #endif
    }
    //check overlap, check non-wrapping (without touching)
    else if (m_lb2 < m_ub1 && m_ub2 > m_ub1 && m_lb2 > m_lb1 && logic_wrap_int1 == false && logic_wrap_int2 == false){
        logic_I1overlapI2 = true;
        inter[0] = 1;
        joint = {m_lb2, m_ub1};
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic14" << endl;
        #endif
    } else if (m_lb2 < m_lb1 && m_ub2 > m_lb1 && m_ub1 > m_ub2 && logic_wrap_int1 == false && logic_wrap_int2 == false){
        logic_I2overlapI1 = true;
        inter[0] = 1;
        joint = {m_lb1, m_ub2};
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic15" << endl;
        #endif
    }//check I1 wrapping
    else if (m_lb2 < m_ub1 && m_ub2 > m_ub1 && m_ub2 < m_lb1 && logic_wrap_int1 == true && logic_wrap_int2 == false) {
        logic_I1overlapI2 = true;
        inter[0] = 1;
        joint = {m_lb2, m_ub1};
        disjoint1 = {m_lb1, m_ub2};
        disjoint2 = {m_lb1, m_lb2};
        #if DEBUG 
            cout << "logic16" << endl;
        #endif
    } else if (m_lb2 < m_lb1 && m_ub2 > m_lb1 && m_lb2 > m_ub1 && logic_wrap_int1 == true && logic_wrap_int2 == false){
        logic_I2overlapI1 = true;
        inter[0] = 1;
        joint = {m_lb1, m_ub2};
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic17" << endl;
        #endif
    } else if (m_lb2 < m_ub1 && m_lb1 < m_ub2 && logic_wrap_int1 == true && logic_wrap_int2 == false) {
        logic_I1doubleoverlapI2 = true;
        inter[0]  = 1;
        doubleinter = 1;
        joint = {m_lb2, m_ub1};
        joint2 = {m_lb1, m_ub2};
        disjoint1 = {m_ub1, m_lb1};
        disjoint2 = {m_ub2, m_lb2 + 2.0*M_PI};
        #if DEBUG 
            cout << "logic18" << endl;
        #endif
    }//check I2 wrapping
    else if (m_lb1 < m_ub2 && m_ub1 > m_ub2 && m_ub1 < m_lb2 && logic_wrap_int1 == false && logic_wrap_int2 == true){
        logic_I2overlapI1 = true;
        inter[0] = 1;
        joint = {m_lb1, m_ub2};
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic19" << endl;
        #endif
    } else if (m_lb1 < m_lb2 && m_ub1 > m_lb2 && m_lb1 > m_ub2 && logic_wrap_int1 == false && logic_wrap_int2 == true) {
        logic_I1overlapI2 = true;
        inter[0] = 1;
        joint = {m_lb2, m_ub1};
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic20" << endl;
        #endif
    } else if (m_lb1 < m_ub2 && m_lb2 < m_ub1 && logic_wrap_int1 == false && logic_wrap_int2 == true){
        logic_I2doubleoverlapI1 = true;
        inter[0] = 1;
        doubleinter = 1;
        joint = {m_lb1, m_ub2};
        joint2 = {m_lb2, m_ub1};
        disjoint1 = {m_ub2, m_lb2};
        disjoint2 = {m_ub1, m_lb1 + 2.0*M_PI};
        #if DEBUG 
            cout << "logic21" << endl;
        #endif
    }//check for I1 and I2 wrapping
    else if (m_lb1 < m_lb2 && m_lb1 > m_ub2 && logic_wrap_int1 == true && logic_wrap_int2 == true) {
        logic_I1overlapI2 = true;
        inter[0] = 1;
        joint = {m_lb2, m_ub1 + 2.0*M_PI};
        disjoint1 = {m_lb1, m_lb2};
        disjoint2 = {m_ub1, m_ub2};
        #if DEBUG 
            cout << "logic22" << endl;
        #endif
    } else if (m_lb2 < m_lb1 && m_lb2 > m_ub1 && logic_wrap_int1 == true && logic_wrap_int2 == true) {
        logic_I2overlapI1 = true;
        inter[0] = 1;
        joint = {m_lb1, m_ub2 + 2.0*M_PI};
        disjoint1 = {m_lb2, m_lb1};
        disjoint2 = {m_ub2, m_ub1};
        #if DEBUG 
            cout << "logic23" << endl;
        #endif
    } else if (m_lb1 < m_lb2 && m_lb1 <= m_ub2 && logic_wrap_int1 == true && logic_wrap_int2 == true){
        logic_I1doubleoverlapI2 = true;
        inter[0] = 1;
        doubleinter = 1;
        joint = {m_lb1, m_ub2};
        joint2 = {m_lb2, m_ub1 + 2.0*M_PI};
        disjoint1 = {m_ub2, m_lb2};
        disjoint2 = {m_ub1, m_lb1};
        #if DEBUG 
            cout << "logic24" << endl;
        #endif     
    } else if (m_lb2 < m_lb1 && m_lb2 <= m_ub1 && logic_wrap_int1 == true && logic_wrap_int2 == true){
        logic_I2doubleoverlapI1 = true;
        inter[0] = 1;
        doubleinter = 1;
        joint = {m_lb2, m_ub1};
        joint2 = {m_lb1, m_ub2 + 2.0*M_PI};
        disjoint1 = {m_ub2, m_lb2};
        disjoint2 = {m_ub1, m_lb1};
        #if DEBUG 
            cout << "logic25" << endl;
        #endif
    }
    if (joint[1] - joint[0] == 0){
        inter[0] = false;
    }
    if (disjoint1[1] - disjoint1[0] == 0){
        inter[1] = true;
    }
    if (disjoint2[1] - disjoint2[0] == 0){
        inter[2] = true;
    }
    if (joint[1] - joint[0] < 0){
        joint[1] += 2.0*M_PI;
    }
    if (joint[1] - joint[0] > 2*M_PI){
        joint[1] = joint[1] - 2*M_PI;
    }
    if (disjoint1[1] - disjoint1[0] < 0){
        disjoint1[1] += 2.0*M_PI;
    }
    if (disjoint2[1] - disjoint2[0] < 0){
        disjoint2[1] += 2.0*M_PI;
    }
    out.inter = inter;
    out.doubleinter = doubleinter;
    out.joint = joint;
    out.joint2 = joint2;
    out.disjoint1 = disjoint1;
    out.disjoint2 = disjoint2;
    #if DEBUG 
        cout << "joint: " << joint << endl;
        cout << "joint2: " << joint2 << endl;
        cout << "disjoint1: " << disjoint1 << endl;
        cout << "disjoint2: " << disjoint2 << endl;
    #endif
    return out;
}; 

bool check_inclusion(vector<int> idx1, vector<int> idx2_set){
    bool logic = false;
    for (int i = 0; i < idx2_set.size(); i +=2) {
        if (idx1[0] == idx2_set[i] && idx1[1] == idx2_set[i + 1]) { 
            logic = true;
            break;
        }
    }
    return logic;
};

bool check_int_in_list(vector<double> int1, vector<vector<double>> int_list){
    bool inc = false;
    auto it = find(int_list.begin(), int_list.end(), int1);
    if (it != int_list.end()){
        inc = true;
    }
    return inc;
};

int last_element(vector<vector<double>> int_list){
    int last_el;
    for (int i = int_list.size() - 1; i >= 0; --i) {
        if (!int_list[i].empty()) {
            last_el = i;
            break;
        }
    }
    return last_el;
};

remainder_out disjoint_remainder(remainder_out r_out){
    vector<double> int1 = r_out.int_list[r_out.k];
    vector<int> w_int1 = r_out.w_list[r_out.k];
    vector<int> w_int2, temp_w_int1;
    vector<vector<bool>> logic_inter(r_out.d_ints.size(), vector<bool>(3, false));
    vector<double> int2;
    inter_out int_out;
    int last_el = last_element(r_out.int_list);
    bool all_false_col;
    int d_int_size = r_out.d_ints.size();
    int int_list_size = r_out.int_list.size();
    if (d_int_size < 1){
        r_out.d_ints.push_back(int1);
        r_out.w_ints.push_back(w_int1);
    } else {
        for (int n = 0; n < d_int_size; n++){
            int2 = r_out.d_ints[n];
            temp_w_int1 = w_int1;
            w_int2 = r_out.w_ints[n];
            
            if (!int2.empty() && !int1.empty()){
                int_out = intersection(int1, int2, int_out);
                logic_inter[n] = int_out.inter;
                temp_w_int1.insert(temp_w_int1.end(), w_int2.begin(), w_int2.end());
                if (!int_out.inter[1] && !check_int_in_list(int_out.disjoint1,  r_out.d_ints) && !check_int_in_list(int_out.disjoint1,  r_out.int_list)){
                    if (last_el < int_list_size - 1){
                        r_out.int_list[last_el + 1] = int_out.disjoint1;
                        r_out.w_list[last_el + 1] = temp_w_int1;  
                    } else {
                        r_out.int_list.push_back(int_out.disjoint1);
                        r_out.w_list.push_back(temp_w_int1);
                    }
                    last_el++;
                }
                
                if (!int_out.inter[2] && !check_int_in_list(int_out.disjoint2,  r_out.d_ints) && !check_int_in_list(int_out.disjoint2,  r_out.int_list)){
                    if (last_el < int_list_size - 1){
                        r_out.int_list[last_el + 1] = int_out.disjoint2;
                        r_out.w_list[last_el + 1] = temp_w_int1;  
                    } else {
                        r_out.int_list.push_back(int_out.disjoint2);
                        r_out.w_list.push_back(temp_w_int1);
                    }
                    last_el++;     
                }
                
            }
        }
        all_false_col = true;
        for (const auto& row : logic_inter) {
            if (!row.empty() && row[0]) { 
                all_false_col = false;
                break;
            }
        }
        if (all_false_col){
            r_out.d_ints.push_back(int1);
            r_out.w_ints.push_back(w_int1);
        }
    }
    return r_out;
};

bool element_of_int(double val, vector<double> interval){
    double m_lb = modified_mod_2pi(interval[0]);
    double m_ub = modified_mod_2pi(interval[1]);
    bool logic_wrap = false, el_of = false;
    if (m_lb > m_ub){
        logic_wrap = true;
    }
    if (!logic_wrap && val > m_lb && val < m_ub){
        el_of = true;
    } else if (logic_wrap && val < m_ub){
        el_of = true;
    } else if (logic_wrap && val > m_lb){
        el_of = true;
    }
    return el_of;
};

tuple<disjoint_ints, vector<vector<vector<int>>>> RiskFunction::_intersection_perms(L_tau L_t,  L_inter L_int){
    int N_lvl = _n_ints;
    int count, last_el;
    remainder_out r_out;
    inter_out out;
    vector<double> int1, int2;
    vector<int> int1_idx, int2_idx, temp_int1_idx;
    
    for (int tau = 0; tau < _n_ints; tau++){ 
        count = 0;
        for (int i = 0; i < N_lvl; i++){
            int1 = L_int[0][i];
            int1_idx = L_t[0][i];
            if (!int1.empty()){
                for (int j = 0; j < N_lvl; j++){
                    temp_int1_idx = int1_idx;
                    int2 = L_int[tau][j];
                    int2_idx = L_t[tau][j];
                    if (!int2.empty() && !check_inclusion(int1_idx, int2_idx)){
                        out = intersection(int1, int2, out);
                        if (out.inter[0] && !check_int_in_list(out.joint,  L_int[tau + 1])){
                            if (!out.doubleinter){
                                temp_int1_idx.insert(temp_int1_idx.end(), int2_idx.begin(), int2_idx.end());
                                L_t[tau + 1][count] = temp_int1_idx;
                                L_int[tau + 1][count] = out.joint;
                                count++;
                            } else {
                                temp_int1_idx.insert(temp_int1_idx.end(), int2_idx.begin(), int2_idx.end());
                                L_t[tau + 1][count] = temp_int1_idx;
                                L_t[tau + 1][count + 1] = temp_int1_idx;
                                L_int[tau + 1][count] = out.joint;
                                L_int[tau + 1][count + 1] = out.joint2;
                                count += 2;
                            }
                        }
                    }
                    else {
                        break;
                    }
                }
            }
            else {
                break;
            }
        }
        N_lvl = _n_max;
    }

    for (int lvl = _n_ints - 1; lvl > -1; lvl--){
        r_out.k = 0;
        bool not_done = true;
        if (!L_int[lvl][0].empty()){
            int1 = L_int[lvl][0];
            r_out.int_list = L_int[lvl];
            r_out.w_list   = L_t[lvl];
            while (not_done){
                r_out = disjoint_remainder(r_out);
                r_out.k++;
                if (r_out.k > last_element(r_out.int_list)){
                    not_done = false;
                }
            }
        }
    }
    int N_disjoint_ints = r_out.d_ints.size();
    double m_mean;
    vector<vector<vector<int>>> idx_in_disjoint(N_disjoint_ints);
    vector<double> d_int, j_int;
    for (int k = 0; k < N_disjoint_ints; k++){
        d_int = r_out.d_ints[k];
        m_mean = modified_mod_2pi(0.5*(d_int[1] + d_int[0]));
        for (int m = 0; m < _n_ints; m++){
            if (element_of_int(m_mean, L_int[0][m])){
                idx_in_disjoint[k].push_back(L_t[0][m]);
            }
        }
    }
    return make_tuple(r_out.d_ints, idx_in_disjoint);
}