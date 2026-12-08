/*
 * Copyright (c) 2025 Christoph H. Egerland
 * SPDX-License-Identifier: MIT
 */
#ifndef LTEMODELSPHERE_H
#define LTEMODELSPHERE_H

#include "LTEModel.h"

namespace libskit {

/**
 * @brief LTE model for a homogeneous hemispherical plasma viewed along its axis.
 *
 * The existing LTE parameters are retained; `length` is the hemisphere's
 * radius and therefore the maximum path length through the plasma.
 */
struct LTEModelSphere : public LTEModel {
  using LTEModel::LTEModel;

  /** @brief Create an exact copy of the hemispherical LTE model. */
  std::shared_ptr<PlasmaModel> clone() const override;

  /**
   * @brief Calculate disk-averaged irradiance over the hemisphere's chords.
   */
  Eigen::VectorXd
  calculate_irradiance(const Eigen::VectorXd &wavelengths) const override;
};

} // namespace libskit

#endif // LTEMODELSPHERE_H
