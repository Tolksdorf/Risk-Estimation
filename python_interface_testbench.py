# Written by Leon Tolksdorf, 2025. Please refer to: 

# @article{RiskEstimation,
#   title   = {Risk Estimation For Automated Driving},
#   author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
#   journal = {arXiv preprint},
#   year    = {2026}
# }

import ctypes, os
import numpy as np

class RiskFunctionInterface:
    def __init__(self, risk_perspective, project_dir, config_path):
        match risk_perspective:
            case "egoistic":
                _perspective = int(0)
            case "altruistic":
                _perspective = int(1)
        
        self.lib = ctypes.cdll.LoadLibrary(os.path.join(project_dir, 'build/lib_risk_function.so'))
        ###define argument types and return types
        self.lib.Risk_Function.argtypes = [ctypes.c_char_p,                            #config_path
                                           ctypes.POINTER(ctypes.c_int)]               #risk_perspective
        self.lib.Risk_Function.restype = ctypes.c_void_p                               #object that es returned by constrution

        self.lib.stochastic_risk_calc.argtypes = [ctypes.c_void_p,                                #risk function object
                                                  ctypes.POINTER(ctypes.c_double),                #y
                                                  ctypes.POINTER(ctypes.c_double),                #v
                                                  ctypes.POINTER(ctypes.c_double),                #mu_y
                                                  ctypes.POINTER(ctypes.c_double),                #mu_v
                                                  ctypes.POINTER(ctypes.c_double),                #Sigma
                                                  ctypes.POINTER(ctypes.c_double),                #v_lb
                                                  ctypes.POINTER(ctypes.c_double),                #v_ub
                                                  ctypes.POINTER(ctypes.c_double)]                #risk_out
        
        self.lib.deterministic_risk_calc.argtypes = [ctypes.c_void_p,                                #risk function object
                                                     ctypes.POINTER(ctypes.c_double),                #y1
                                                     ctypes.POINTER(ctypes.c_double),                #v1
                                                     ctypes.POINTER(ctypes.c_double),                #y2
                                                     ctypes.POINTER(ctypes.c_double),                #v2
                                                     ctypes.POINTER(ctypes.c_double)]                #risk_out
        
        self.lib.risk_fu_delete.argtypes = [ctypes.c_void_p]

        ###initialize risk function
        risk_perspective_ptr = ctypes.pointer(ctypes.c_int(_perspective))              #pointer to variable
        self.risk_fu_obj = self.lib.Risk_Function(config_path.encode('utf-8'),
                                                  risk_perspective_ptr)
    
    def calc_stochastic_risk(self, y: np.array, v: np.float64, mu_y: np.array, mu_v: np.float64, Sigma: np.array, v_lb: np.float64, v_ub: np.float64):
        risk_out     = ctypes.c_double(0.0)
        y_ptr        = y.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        mu_y_ptr     = mu_y.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        Sigma_ptr    = Sigma.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        v_ptr        = ctypes.pointer(ctypes.c_double(float(v)))
        mu_v_ptr     = ctypes.pointer(ctypes.c_double(float(mu_v)))
        v_lb_ptr     = ctypes.pointer(ctypes.c_double(float(v_lb)))
        v_ub_ptr     = ctypes.pointer(ctypes.c_double(float(v_ub)))
        risk_out_ptr = ctypes.pointer(risk_out)

        self.lib.stochastic_risk_calc(self.risk_fu_obj,
                                      y_ptr,
                                      v_ptr,
                                      mu_y_ptr,
                                      mu_v_ptr,
                                      Sigma_ptr,
                                      v_lb_ptr,
                                      v_ub_ptr,
                                      risk_out_ptr)
        return risk_out.value

    def calc_deterministic_risk(self, y1: np.array, v1: np.float64, y2: np.array, v2: np.float64):
        risk_out     = ctypes.c_double(0.0)
        y1_ptr       = y1.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        y2_ptr       = y2.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        v1_ptr       = ctypes.pointer(ctypes.c_double(float(v1)))
        v2_ptr       = ctypes.pointer(ctypes.c_double(float(v2)))
        risk_out_ptr = ctypes.pointer(risk_out)

        self.lib.deterministic_risk_calc(self.risk_fu_obj,
                                         y1_ptr,
                                         v1_ptr,
                                         y2_ptr,
                                         v2_ptr,
                                         risk_out_ptr)
        return risk_out.value

if __name__ == "__main__":
    #set configuration and exemplary variables 
    config = 'default_config.json'
    perspective = 'egoistic'
    y_e = np.array([0, 0, 0], dtype=np.float64)
    v_e = 15
    mu_y_o = np.array([0, 0, 0], dtype=np.float64)
    mu_v_o = 5
    Sigma_o = np.array([1, 1, 1, 1], dtype=np.float64)
    v_lb_o = 4.5
    v_ub_o = 5.5
    current_dir = os.path.dirname(os.path.realpath(__file__))
    config_path = os.path.join(current_dir, 'configs', config)

    RiskFunction = RiskFunctionInterface(risk_perspective=perspective, project_dir=current_dir, config_path=config_path)
    stochastic_risk = RiskFunction.calc_stochastic_risk(y=y_e, v=v_e, mu_y=mu_y_o, mu_v=mu_v_o, Sigma=Sigma_o, v_lb=v_lb_o, v_ub=v_ub_o)
    deterministic_risk = RiskFunction.calc_deterministic_risk(y1=y_e, v1=v_e, y2=mu_y_o, v2=mu_v_o)
    print(f"The estimated stochastic risk is: {stochastic_risk}, the estimated deterministic risk is: {deterministic_risk}")