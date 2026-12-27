/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2025}
}
*/
#include "include/wrapper_class.hpp"

using namespace std;

WrapperClass::WrapperClass(const char* config_path, int* risk_perspective){
    cout << "******************Initializing Risk Function******************" << "\n";
    //load config
    ifstream file(config_path);
    file >> _config;
    load_risk_paras(&_paras, _config);
    //intialize the risk function
    _risk_fu = RiskFunction(*risk_perspective, &_paras);
    cout << "************Finished Risk Function Initialization*************" << "\n";
}

void WrapperClass::estimate_stochastic_risk(double* y, double* v, double* mu_y, double* mu_v, 
                                            double* Sigma, double* v_lb, double* v_ub, double* risk_out){
    _stochastic_riskfu_args["_y_e"]        = {y[0], y[1], y[2]};
    _stochastic_riskfu_args["_v_e"]        = *v;
    _stochastic_riskfu_args["_mu_o"]       = {mu_y[0], mu_y[1], mu_y[2]};
    _stochastic_riskfu_args["_mu_v_o"]     = *mu_v;
    _stochastic_riskfu_args["_sigma_conf"] = {Sigma[0], Sigma[1], Sigma[2]};
    _stochastic_riskfu_args["_sigma_v"]    = Sigma[3];
    _stochastic_riskfu_args["_v_lb"]       = *v_lb;
    _stochastic_riskfu_args["_v_ub"]       = *v_ub;
    *risk_out =  double(_risk_fu.f_stochastic_risk(_stochastic_riskfu_args).at("stochastic_risk"));

}

void WrapperClass::estimate_deterministic_risk(double* y1, double* v1, double* y2, double* v2, double* risk_out){
    _deterministic_riskfu_args["y1"]        = {y1[0], y1[1], y1[2]};
    _deterministic_riskfu_args["v1"]        = *v1;
    _deterministic_riskfu_args["y2"]        = {y2[0], y2[1], y2[2]};
    _deterministic_riskfu_args["v2"]        = *v2;
    *risk_out =  double(_risk_fu.f_deterministic_circ_risk(_deterministic_riskfu_args).at("deterministic_circ_risk"));
}

extern "C" {
 
    WrapperClass* Risk_Function(const char* config_path, int* risk_perspective){ //returns a pointer to WrapperClass
        return new WrapperClass(config_path, risk_perspective);
    }
    void stochastic_risk_calc(WrapperClass* obj, double* y, double* v, double* mu_y, double* mu_v, 
                              double* Sigma, double* v_lb, double* v_ub, double* risk_out){
        obj->estimate_stochastic_risk(y, v, mu_y, mu_v, Sigma, v_lb, v_ub, risk_out);
    }
    void deterministic_risk_calc(WrapperClass* obj, double* y1, double* v1, double* y2, double* v2, double* risk_out){
        obj->estimate_deterministic_risk(y1, v1, y2, v2, risk_out);
    }
    void risk_fu_delete(WrapperClass* obj){
        delete obj;
    }
};