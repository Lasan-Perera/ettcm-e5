// C++ reference dumps for the Python port, built against the official,
// unmodified ETTCM headers (see CMakeLists.txt).
//
//   cpp_ref mm <model> <inputs.txt> <outputs.txt>
//       inputs : one row per sample   p0 p1 f0 f1 rho dt theta[0..NVars-1]
//       outputs: one row per sample, space-separated, row-major 2xNVars blocks
//                b(p,f)  b(p,f,rho)  jacobian(dt,p,f)  jacobian(dt,p,f,rho)
//                lambda_col(2)  [b_param(p,f)  b_param(p,f,rho)  (param 6-DOF)]
//       lambda_col is the inverse-depth column built in
//       GlobalMotionInverseDepth::operator() for non-parameterized models:
//           jac.col(NVars) = jac.leftCols<NV>() * motion_vars.head<NV>()
//
//   cpp_ref trace <model> <events.es> <calib.txt> <out.bin> [s e m l t]
//       Same pipeline as src/global_divergence.hpp (leaky sampling ->
//       rectification -> global decay -> GlobalMotionInverseDepth), but every
//       estimator output is written to out.bin:
//           uint32 n_vars, then per event (packed, little endian)
//           uint64 t, uint16 x_original, uint16 y_original,
//           float motion_vars[n_vars], float vx, float vy,
//           float inverse_depth, float decay
//
// model: scaling | driving | translation | six_dof | param_six_dof

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ETTCM.hpp"
#include "sepia.hpp"

using namespace ETTCM;

namespace
{
template <typename M>
void
write_block(std::ostream& out, const Matrix<float, M::NDims, M::NVars>& b)
{
  for (int r = 0; r < M::NDims; ++r)
  {
    for (int c = 0; c < M::NVars; ++c)
    {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.9g ", static_cast<double>(b(r, c)));
      out << buf;
    }
  }
}

template <typename M>
int
run_mm(const std::string& in_path, const std::string& out_path)
{
  std::ifstream in(in_path);
  std::ofstream out(out_path);
  if (!in.good() || !out.good())
  {
    std::cerr << "cannot open " << in_path << " / " << out_path << "\n";
    return 1;
  }
  float p0, p1, f0, f1, rho, dt;
  while (in >> p0 >> p1 >> f0 >> f1 >> rho >> dt)
  {
    Vector<float, M::NVars> theta;
    for (int k = 0; k < M::NVars; ++k)
    {
      in >> theta(k);
    }
    const Vector<float, M::NDims> p(p0, p1);
    const Vector<float, M::NDims> f(f0, f1);
    write_block<M>(out, M::b_matrix(p, f));
    write_block<M>(out, M::b_matrix(p, f, rho));
    write_block<M>(out, M::jacobian(dt, p, f));
    const Matrix<float, M::NDims, M::NVars> jac(M::jacobian(dt, p, f, rho));
    write_block<M>(out, jac);
    const Vector<float, M::NDims> lam(jac.template leftCols<M::NV>() *
                                      theta.template head<M::NV>());
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g %.9g", static_cast<double>(lam(0)),
                  static_cast<double>(lam(1)));
    out << buf;
    if constexpr (std::is_same<M, ParameterizedSixDOF>::value)
    {
      out << " ";
      write_block<M>(out, M::b_matrix_param(p, f));
      write_block<M>(out, M::b_matrix_param(p, f, rho));
    }
    out << "\n";
  }
  return 0;
}

template <typename MotionModel>
int
run_trace(const std::string& filename, const std::string& calibration_filename,
          const std::string& out_path, uint16_t spatial_window,
          float weight_thresh, float motion_vars_prior, float lambda_prior,
          uint64_t t_decay_first)
{
  typedef sepia::dvs_event Event;
  constexpr sepia::type Type = sepia::type::dvs;
  const auto header = sepia::read_header(sepia::filename_to_ifstream(filename));

  std::ofstream out(out_path, std::ios::binary);
  const uint32_t n_vars = MotionModel::NVars;
  out.write(reinterpret_cast<const char*>(&n_vars), sizeof(n_vars));

  auto rectify = make_rectify(calibration_filename, 0, 1, 1);

  Decay event_decay;
  auto global_decay = make_global_decay<RectifiedEvent>(
      t_decay_first,
      [](RectifiedEvent event, float decay, float n_decay, float t_decay,
         float rate) -> Decay {
        return {event.t, decay, n_decay, t_decay, rate};
      },
      [&](Decay decay) { event_decay = decay; });

  uint64_t n_out = 0;
  auto global_motion =
      make_global_motion_inverse_depth<RectifiedEvent, MotionModel>(
          spatial_window, weight_thresh, motion_vars_prior, lambda_prior,
          event_decay, rectify,
          [](RectifiedEvent event, Vector<float, MotionModel::NVars> motion_vars,
             Vector<float, MotionModel::NDims> v, float inverse_depth)
              -> GlobalMotionInverseDepthEvent<MotionModel> {
            return {event.t, event.x_original, event.y_original, event.x,
                    event.y, motion_vars, v(0), v(1), inverse_depth,
                    event.is_increase};
          },
          [&](GlobalMotionInverseDepthEvent<MotionModel> m) {
            out.write(reinterpret_cast<const char*>(&m.t), sizeof(m.t));
            out.write(reinterpret_cast<const char*>(&m.x_original), 2);
            out.write(reinterpret_cast<const char*>(&m.y_original), 2);
            for (int k = 0; k < MotionModel::NVars; ++k)
            {
              const float v = m.motion_vars(k);
              out.write(reinterpret_cast<const char*>(&v), 4);
            }
            const float rest[4] = {m.vx, m.vy, m.inverse_depth,
                                   event_decay.decay};
            out.write(reinterpret_cast<const char*>(rest), sizeof(rest));
            ++n_out;
          });

  auto leaky_sampling = make_leaky_sampling<Event>(
      header.width, header.height, 1, 1,
      [](Event event, uint16_t x, uint16_t y) -> LeakyEvent {
        return {event.t, event.x, event.y, x, y, event.is_increase};
      },
      [&](LeakyEvent event) {
        const CvVector<float, 2>& p = rectify.map(event.x, event.y);
        const short x = static_cast<short>(std::round(p[0]));
        const short y = static_cast<short>(std::round(p[1]));
        if (0 <= x && x < rectify.width() && 0 <= y && y < rectify.height())
        {
          const RectifiedEvent event_rectified{
              event.t, event.x, event.y, p[0], p[1], event.is_increase};
          global_decay(event_rectified);
          global_motion(event_rectified);
        }
      });

  sepia::join_observable<Type>(sepia::filename_to_ifstream(filename),
                               leaky_sampling);
  std::cout << "events written: " << n_out << "\n";
  return 0;
}

template <template <typename> class Fn, typename... Args>
int
dispatch(const std::string& model, Args&&... args)
{
  if (model == "scaling") return Fn<Scaling>::run(args...);
  if (model == "driving") return Fn<Driving>::run(args...);
  if (model == "translation") return Fn<Translation3D>::run(args...);
  if (model == "six_dof") return Fn<SixDOF>::run(args...);
  if (model == "param_six_dof") return Fn<ParameterizedSixDOF>::run(args...);
  std::cerr << "unknown model " << model << "\n";
  return 2;
}

template <typename M>
struct MM
{
  static int
  run(const std::string& a, const std::string& b)
  {
    return run_mm<M>(a, b);
  }
};

template <typename M>
struct Trace
{
  template <typename... Args>
  static int
  run(Args&&... args)
  {
    return run_trace<M>(args...);
  }
};
}  // namespace

int
main(int argc, char* argv[])
{
  const std::string usage =
      "usage: cpp_ref mm <model> <inputs.txt> <outputs.txt>\n"
      "       cpp_ref trace <model> <events.es> <calib.txt> <out.bin> "
      "[s=3 e=0.01 m=1000 l=1 t=10000]\n";
  if (argc < 2)
  {
    std::cerr << usage;
    return 2;
  }
  const std::string cmd = argv[1];
  if (cmd == "mm" && argc == 5)
  {
    return dispatch<MM>(argv[2], std::string(argv[3]), std::string(argv[4]));
  }
  if (cmd == "trace" && argc >= 6)
  {
    const uint16_t s = argc > 6 ? std::stoi(argv[6]) : 3;
    const float e = argc > 7 ? std::stof(argv[7]) : 0.01f;
    const float m = argc > 8 ? std::stof(argv[8]) : 1000.0f;
    const float l = argc > 9 ? std::stof(argv[9]) : 1.0f;
    const uint64_t t = argc > 10 ? std::stoull(argv[10]) : 10000;
    try
    {
      return dispatch<Trace>(argv[2], std::string(argv[3]),
                             std::string(argv[4]), std::string(argv[5]), s, e,
                             m, l, t);
    }
    catch (const std::exception& ex)
    {
      std::cerr << ex.what() << "\n";
      return 1;
    }
  }
  std::cerr << usage;
  return 2;
}
