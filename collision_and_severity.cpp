#include <eigen3/Eigen/Dense>
#include <casadi/casadi.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "include/risk_function.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using casadi::Slice;
using casadi::SX;

namespace
{

//constants
const double kPi    = std::acos(-1.0);
const double kTwoPi = 2.0 * kPi;
constexpr double kAngleEps = 1e-10;

struct LinearInterval{
    double lo;
    double hi;
    int original_id;
};

struct DisjointSegment{
    double lo;
    double hi;
    std::vector<int> covering_ids;
};

double normalize_angle(double angle){
    double result = std::fmod(angle, kTwoPi);
    if (result < 0.0)
        result += kTwoPi;
    //protect against roundoff producing something essentially equal to 2*pi.
    if (result >= kTwoPi - kAngleEps)
        result = 0.0;
    return result;
}

std::vector<LinearInterval> split_circular_interval(double start, double end, int original_id){
    std::vector<LinearInterval> result;
    const double raw_span = end - start;

    //full interval
    if (raw_span >= kTwoPi - kAngleEps){
        result.push_back({0.0, kTwoPi, original_id});
        return result;
    }

    const double lo = normalize_angle(start);
    const double hi = normalize_angle(end);

    //zero-length interval.
    if (std::abs(lo - hi) <= kAngleEps)
        return result;

    //non-wrapping interval.
    if (lo < hi){
        result.push_back({lo, hi, original_id});
        return result;
    }

    //wrapping interval:
    if (kTwoPi - lo > kAngleEps)
        result.push_back({lo, kTwoPi, original_id});

    if (hi > kAngleEps)
        result.push_back({0.0, hi, original_id});

    return result;
}

std::vector<double>sort_and_unique_endpoints(std::vector<double> endpoints){
    std::sort(endpoints.begin(), endpoints.end());
    std::vector<double> unique;
    unique.reserve(endpoints.size());

    for (double value : endpoints){
        if (unique.empty() || std::abs(value - unique.back()) > kAngleEps){
            unique.push_back(value);
        }
    }

    return unique;
}



//check whether an interior point is contained in a linear interval
bool contains(const LinearInterval& interval, double value){
    return value >= interval.lo - kAngleEps && value <= interval.hi + kAngleEps;
}


//compare two coverage sets
bool same_coverage(const std::vector<int>& a, const std::vector<int>& b){
    return a == b;
}

std::vector<DisjointSegment>
partition_intervals(const MatrixXd& all_intervals, int row, int n_intervals){
    //each original circular interval can produce at most two linear pieces.
    std::vector<std::vector<LinearInterval>> pieces_by_original(
        n_intervals);

    std::vector<double> endpoints;
    endpoints.reserve(2 + 4 * n_intervals);

    //always include the circular domain boundaries.
    endpoints.push_back(0.0);
    endpoints.push_back(kTwoPi);

    for (int interval_id = 0; interval_id < n_intervals; interval_id++){
        const int start_col = 2 * interval_id;
        const int end_col   = start_col + 1;
        const double start = all_intervals(row, start_col);
        const double end = all_intervals(row, end_col);

        auto pieces = split_circular_interval(start, end, interval_id);

        for (const auto& piece : pieces){
            endpoints.push_back(piece.lo);
            endpoints.push_back(piece.hi);
        }

        pieces_by_original[interval_id] = std::move(pieces);
    }

    //sort all endpoints.
    endpoints = sort_and_unique_endpoints(std::move(endpoints));

    std::vector<DisjointSegment> segments;

    if (endpoints.size() < 2)
        return segments;

    //every pair of consecutive endpoints defines an elementary segment.
    for (std::size_t endpoint_id = 0; endpoint_id + 1 < endpoints.size(); endpoint_id++){
        const double lo = endpoints[endpoint_id];
        const double hi = endpoints[endpoint_id + 1];

        if (hi - lo <= kAngleEps)
            continue;

        const double midpoint = 0.5 * (lo+hi);
        std::vector<int> covering_ids; 
        covering_ids.reserve(n_intervals);

        for (int original_id = 0; original_id < n_intervals; original_id++){
            bool covered = false;

            for (const auto& piece : pieces_by_original[original_id]){
                if (contains(piece, midpoint)){
                    covered = true;
                    break;
                }
            }

            if (covered)
                covering_ids.push_back(original_id);
        }

        //this elementary segment is not part of any collision interval
        if (covering_ids.empty())
            continue;

        if (!segments.empty() && std::abs(segments.back().hi - lo) <= kAngleEps && same_coverage(segments.back().covering_ids, covering_ids)){
            segments.back().hi = hi;
        }
        else{
            segments.push_back({lo, hi, std::move(covering_ids)});
        }
    }

    return segments;
}

} // anonymous namespace

void RiskFunction::_collision_and_severity(SX* total_severity_out){
    if (total_severity_out == nullptr)
    {
        throw std::invalid_argument(
            "_collision_and_severity(): "
            "total_severity_out must not be nullptr");
    }

    //check dimensions
    if (_n_cols % 2 != 0){
        throw std::runtime_error(
            "_collision_and_severity(): "
            "_all_int must contain pairs of "
            "[lower, upper] columns");
    }

    const int n_intervals = _n_cols / 2;

    if (n_intervals != _n_ints){
        throw std::runtime_error(
            "_collision_and_severity(): "
            "_n_ints does not match _n_cols / 2");
    }

    if (_all_int.rows() != _n_rows || _all_int.cols() != _n_cols){
        throw std::runtime_error(
            "_collision_and_severity(): "
            "_all_int dimensions do not agree with "
            "_n_rows/_n_cols");
    }

    //1. calculate severity for each ORIGINAL collision interval.

    SX severities_SX(_n_rows, n_intervals);

    for (int interval_id = 0; interval_id < n_intervals; interval_id++){
        const int col0 = 2 * interval_id;
        const int col1 = col0 + 1;
        const int ego_cir_nr = static_cast<int>(_cir_nbr(0, col0)) - 1;
        const int obj_cir_nr = static_cast<int>(_cir_nbr(0, col1)) - 1;

        if (ego_cir_nr < 0 || obj_cir_nr < 0){
            throw std::runtime_error(
                "_collision_and_severity(): "
                "invalid circle number in _cir_nbr");
        }

        if (_perspective == 0){_W_s = _paras.severity_weighting_e[ego_cir_nr][obj_cir_nr];}
        else if (_perspective == 1){_W_s = _paras.severity_weighting_o[ego_cir_nr][obj_cir_nr];}
        else {
            throw std::runtime_error(
                "_collision_and_severity(): "
                "unknown _perspective");
        }

        severities_SX(Slice(), interval_id) = _stochastic_severity_function(ego_cir_nr, obj_cir_nr);
    }

    //2. partition every row independently.
    std::vector<std::vector<DisjointSegment>>segments_by_row(_n_rows);
    int max_segment_count = 0;

    for (int row = 0; row < _n_rows; ++row){
        segments_by_row[row] = partition_intervals(_all_int, row, n_intervals);
        max_segment_count = std::max(max_segment_count,static_cast<int>(segments_by_row[row].size()));
    }

    //number of disjoint intervals required by any row.
    _n_d_ints = max_segment_count;

    //3. Build _thetas.
    MatrixXd disjoint_ints_out = MatrixXd::Zero(_n_rows, 2 * max_segment_count);

    for (int row = 0; row < _n_rows; ++row){
        const auto& segments = segments_by_row[row];

        for (std::size_t segment_id = 0; segment_id < segments.size(); ++segment_id){
            const auto& segment = segments[segment_id];
            disjoint_ints_out(row, 2 * static_cast<int>(segment_id)) = segment.lo;
            disjoint_ints_out(row,2 * static_cast<int>(segment_id) + 1) = segment.hi;
        }
    }

    //4. Compute mean severity for every disjoint segment.
    const int severity_output_cols = _n_max * 2;

    if (max_segment_count > severity_output_cols){
        throw std::runtime_error(
            "_collision_and_severity(): "
            "number of disjoint intervals exceeds "
            "_n_max * 2");
    }

    SX avg_severities =SX::zeros(_n_rows, severity_output_cols);

    for (int row = 0; row < _n_rows; ++row){
        const auto& segments = segments_by_row[row];
        for (std::size_t segment_id = 0; segment_id < segments.size(); ++segment_id){
            const auto& covering_ids =segments[segment_id].covering_ids;
            if (covering_ids.empty())
                continue;
            SX severity_sum = 0.0;
            for (const int original_id : covering_ids){
                severity_sum += severities_SX(row, original_id);
            }

            avg_severities(row, static_cast<int>(segment_id)) = severity_sum / static_cast<double>(covering_ids.size());
        }
    }

    //5. Outputs.
    _thetas = std::move(disjoint_ints_out);
    *total_severity_out = avg_severities;
}