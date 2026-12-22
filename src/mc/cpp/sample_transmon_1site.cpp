/*
Generate one-dimensional transmon phase configurations with local Metropolis
updates.

Inputs: time-slice count Nt, total time t, charging energy E_C, Josephson energy
E_J, decorrelation sweeps, sample count, output path, and optional RNG seed.
Output: binary file with dof and sample-count integers followed by sampled
doubles in Eigen column-major order.
*/
#include <iostream>
#include <Eigen/Dense>
#include <fstream>
#include <ctime> // Timer
#include <stdio.h>
#include "monte_carlo.hpp"

typedef std::complex<double> dcomp;
const dcomp I(0, 1);
const double PI = std::atan(1.0) * 4;

mc::Random rng;

// Functions
struct Index
{
    int x0, x1;
};

// Physical parameters and Monte Carlo controls for the transmon chain.
struct params
{
    int nt, dof;
    double E_C, E_J, t, dt, delta;
    double C;
    double k_self, j_site;

    int n_decor, n_thermal, n_conf;
};

/*
inline int Idx(int x0, int x1, int nt, int nx)
{
    return (x1 % nx) + nx * (x0 % nt);
}

Index Idx_inv(int n, int nx)
{
    struct Index idx;
    idx.x0 = n / nx;
    idx.x1 = n % nx;
    return idx;
}
*/

// Return the complex log determinant and optionally store the matrix inverse.
dcomp Log_Det(const Eigen::MatrixXcd &m, Eigen::MatrixXcd *inv = NULL)
{
    Eigen::PartialPivLU<Eigen::MatrixXcd> lu(m); // LU decomposition of M
    dcomp res = 0;
    for (int i = 0; i < m.col(0).size(); ++i)
        res += log(lu.matrixLU()(i, i)); // Calculating LogDet

    res += (lu.permutationP().determinant() == -1) ? I * PI : 0.0;
    res -= I * 2.0 * PI * round(res.imag() / (2.0 * PI));
    if (inv != NULL)
        *inv = lu.inverse();
    return res;
}

// Metropolis
// Evaluate the complete periodic transmon action for phase configuration A.
double Action(Eigen::ArrayXd &A, int n, params &p)
{
    double pot, kin, diff;

    kin = 0.0;
    pot = 0.0;

    for (int i=0; i<p.dof; i++)
    {
        diff = A[(i+1)%p.dof] - A[i];

        kin += diff*diff;

        pot += std::cos(A[i]);
    }


    kin = 1./8 * p.C * kin / p.dt;
    pot = -p.E_J * pot * p.dt;

    return kin+pot;
}


// Compute the exact O(1) action change for updating A[n] by step.
inline double Delta_Action(const Eigen::ArrayXd &A, int n, double step, const params &p)
{
    const int prev = (n == 0) ? (p.dof - 1) : (n - 1);
    const int next = (n + 1 == p.dof) ? 0 : (n + 1);
    const double old_val = A[n];
    const double new_val = old_val + step;

    return step * p.k_self * (new_val + old_val - A[prev] - A[next])
           - p.j_site * (std::cos(new_val) - std::cos(old_val));
}

// Propose and accept/reject an in-place local phase change at component n.
inline void Metropolis(Eigen::ArrayXd &A, int n, params &p)
{
    const double step = p.delta * rng.proposal();
    const double dS = Delta_Action(A, n, step, p);
    if (rng.accept(dS))
    {
        A[n] += step;
    }
}

// Collect n_conf phase configurations separated by n_decor sweeps.
Eigen::MatrixXd Sweep(Eigen::ArrayXd &A, params &p)
{
    return mc::sweep(A, p, p.n_decor, Metropolis);
}

// Apply the configured number of thermalization sweeps to the phase state.
void Thermalization(Eigen::ArrayXd &A, params &p)
{
    mc::thermalize(A, p, p.dof, p.n_thermal, Metropolis);
}

// Tune the proposal width until the measured acceptance fraction is in range.
void Calibrate(Eigen::ArrayXd &A, params &p)
{
    mc::calibrate(A, p, p.dof, Metropolis, rng);
}

// Parse transmon parameters and write a binary configuration file.
int main(int argc, char **argv)
{
    struct params p;
    p.delta = 1;

    unsigned int seed = 42;
    std::string output_path;
    CLI::App app{"Generate periodic transmon phase configurations"};
    app.add_option("--nt", p.nt, "Number of time slices")->required();
    app.add_option("--t", p.t, "Total simulation time in nanoseconds")->required();
    app.add_option("--E_C", p.E_C, "Charging energy in GHz")->required();
    app.add_option("--E_J", p.E_J, "Josephson energy in GHz")->required();
    app.add_option("--sweeps", p.n_decor, "Sweeps between samples")->required();
    app.add_option("--samples", p.n_conf, "Number of configurations to generate")->required();
    mc::add_output_options(app, output_path, seed);
    mc::add_thermalization_option(app, p.n_thermal);
    CLI11_PARSE(app, argc, argv);

    p.dof = p.nt;
    p.E_C *= 2 * PI * 1e9;
    p.E_J *= 2 * PI * 1e9;
    p.dt = 1e-9 * p.t / p.nt;
    p.C = 1. / (2. * p.E_C);
    p.k_self = p.C / (4.0 * p.dt);
    p.j_site = p.E_J * p.dt;
    rng.reseed(seed);

    Eigen::ArrayXd configuration = Eigen::ArrayXd::Zero(p.dof); // Cold start

    Calibrate(configuration, p);
    Thermalization(configuration, p);
    Calibrate(configuration, p);
    Eigen::MatrixXd sample = Sweep(configuration, p);

    if (!mc::write_samples(output_path, p.dof, p.n_conf, sample))
    {
        std::cerr << "Error writing sample file.\n";
        return 1;
    }

    return 0;
}