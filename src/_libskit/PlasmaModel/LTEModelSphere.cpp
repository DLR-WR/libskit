/*
 * Copyright (c) 2025 Christoph H. Egerland
 * SPDX-License-Identifier: MIT
 */
#include "LTEModelSphere.h"
#include "physics_kernel.h"

namespace libskit {

std::shared_ptr<PlasmaModel> LTEModelSphere::clone() const {
  return std::make_shared<LTEModelSphere>(*this);
}

Eigen::VectorXd LTEModelSphere::calculate_irradiance(
    const Eigen::VectorXd &wavelengths) const {
  const Eigen::VectorXd emission_coefficient =
      calculate_emission_coefficient(wavelengths);

  const long n = emission_coefficient.size();
  std::vector<double> ec_vec(emission_coefficient.data(),
                             emission_coefficient.data() + n);
  std::vector<double> irradiance;
  physics::apply_rte_hemisphere(wavelengths.data(), n, ec_vec, temperature,
                                length, irradiance);
  return Eigen::Map<Eigen::VectorXd>(irradiance.data(), n);
}

} // namespace libskit
