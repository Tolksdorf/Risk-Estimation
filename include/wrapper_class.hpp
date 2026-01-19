/*
Written by Leon Tolksdorf, 2025. Please refer to: 

@article{RiskEstimation,
  title   = {Risk Estimation For Automated Driving},
  author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
  journal = {arXiv preprint},
  year    = {2026}
}
*/
#include "risk_function.hpp"
#include <casadi/casadi.hpp>

class WrapperClass
{
    public:
        WrapperClass(const char* config_path, int* risk_perspective);
        void estimate_stochastic_risk(double* y, double* v, double* mu_y, double* mu_v, double* Sigma, double* v_lb, double* v_ub, double* risk_out);
        void estimate_deterministic_risk(double* y1, double* v1, double* y2, double* v2, double* risk_out);

    private:
        json _config;
        RiskFunction _risk_fu;
        parameters _paras;
        casadi::DMDict _stochastic_riskfu_args;
        casadi::DMDict _deterministic_riskfu_args;
};