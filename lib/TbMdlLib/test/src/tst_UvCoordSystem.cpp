/*
 Copyright (C) 2010 Kristian Duske

 This file is part of TrenchBroom.

 TrenchBroom is free software: you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.

 TrenchBroom is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with TrenchBroom. If not, see <http://www.gnu.org/licenses/>.
 */

#include "base/Result.h"
#include "mdl/CatchConfig.h"
#include "mdl/ParallelUvCoordSystem.h"
#include "mdl/ParaxialUvCoordSystem.h"
#include "mdl/UvAttributes.h"
#include "mdl/UvCoordSystem.h"
#include "mdl/UvUtils.h"

#include "kd/result.h"

#include "vm/approx.h"
#include "vm/mat_ext.h"
#include "vm/plane.h"
#include "vm/scalar.h"
#include "vm/vec_io.h" // IWYU pragma: keep

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

namespace tb::mdl
{
namespace
{

auto createParaxial(const vm::vec3d& normal, const UvAttributes& uvAttributes = {})
{
  return ParaxialUvCoordSystem::createFromNormal(normal, uvAttributes) | kdl::value();
}

auto createParallel(
  const vm::vec3d& uAxis, const vm::vec3d& vAxis, const UvAttributes& uvAttributes = {})
{
  return ParallelUvCoordSystem::createFromAxes(uAxis, vAxis, uvAttributes) | kdl::value();
}

} // namespace

TEST_CASE("UvCoordSystem")
{
  SECTION("takeSnapshot")
  {
    SECTION("paraxial UV axes cannot be snapshotted")
    {
      const auto paraxial = UvCoordSystem{createParaxial(vm::vec3d{0, 0, 1})};
      CHECK(paraxial.takeSnapshot() == std::nullopt);
    }

    SECTION("parallel UV axes can be snapshotted and restored")
    {
      auto parallel =
        UvCoordSystem{createParallel(vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0})};
      const auto snapshot = parallel.takeSnapshot();
      REQUIRE(
        snapshot
        == std::optional{UvCoordSystemSnapshot{vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0}}});

      parallel.reset(vm::vec3d{0, 0, 1});
      REQUIRE(parallel.takeSnapshot() != snapshot);

      parallel.restoreSnapshot(*snapshot);
      CHECK(parallel.uAxis() == vm::vec3d{0, 1, 0});
      CHECK(parallel.vAxis() == vm::vec3d{1, 0, 0});
    }
  }

  SECTION("setUvAttributes")
  {
    const auto normal = vm::vec3d{0, 0, 1};

    SECTION("updates the UV attributes and axes")
    {
      auto system = UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
      REQUIRE(
        system.setUvAttributes(normal, UvAttributes{{1, 2}, {3, 4}, 45.0f}).is_success());
      CHECK(system.uvAttributes() == UvAttributes{{1, 2}, {3, 4}, 45.0f});
    }

    SECTION("leaves the system unchanged if the given attributes are invalid")
    {
      auto system = UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
      const auto before = system;

      const auto nan = std::numeric_limits<float>::quiet_NaN();
      CHECK(
        system.setUvAttributes(normal, UvAttributes{{0, 0}, {1, 1}, nan})
        == Result<void>{Error{"UV attributes are invalid"}});
      CHECK(system == before);
    }

    SECTION("leaves the system unchanged if the resulting matrix is not invertible")
    {
      auto system = UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
      const auto before = system;

      const auto extremeScale = UvAttributes{{0, 0}, {1e30f, 1e30f}, 0.0f};
      CHECK(
        system.setUvAttributes(normal, extremeScale)
        == Result<void>{Error{"UV coordinate system is not invertible"}});
      CHECK(system == before);
    }
  }

  SECTION("rotate")
  {
    const auto normal = vm::vec3d{0, 0, 1};

    SECTION("leaves the system unchanged if the resulting rotation overflows")
    {
      const auto max = std::numeric_limits<float>::max();
      auto system = UvCoordSystem{createParallel(
        vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0}, UvAttributes{{}, {1, 1}, max})};
      const auto before = system;

      // rotating by another huge angle overflows the resulting rotation to infinity --
      // this is the original crash this branch set out to fix
      CHECK(
        system.rotate(normal, max) == Result<void>{Error{"UV attributes are invalid"}});
      CHECK(system == before);
    }
  }

  SECTION("translate")
  {
    const auto normal = vm::vec3d{0, 0, 1};
    const auto offset = vm::vec2f{2, 3};

    SECTION("uses the U axis as horizontal if it is closer to the right axis")
    {
      auto system = UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
      system.translate(normal, vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0}, offset);
      CHECK(system.uvAttributes().offset == vm::vec2f{-2, -3});
    }

    SECTION("uses the V axis as horizontal if it is closer to the right axis")
    {
      auto system = UvCoordSystem{createParallel(vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0})};
      system.translate(normal, vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0}, offset);
      CHECK(system.uvAttributes().offset == vm::vec2f{-3, -2});
    }

    SECTION(
      "falls back to comparing against the up axis if neither axis is clearly closer "
      "to the right axis")
    {
      const auto right = vm::normalize(vm::vec3d{1, 1, 0});

      SECTION("uses the V axis as horizontal if the U axis is closer to the up axis")
      {
        auto system =
          UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
        system.translate(normal, vm::vec3d{1, 0, 0}, right, offset);
        CHECK(system.uvAttributes().offset == vm::vec2f{-3, -2});
      }

      SECTION("uses the U axis as horizontal if the V axis is closer to the up axis")
      {
        auto system =
          UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
        system.translate(normal, vm::vec3d{0, 1, 0}, right, offset);
        CHECK(system.uvAttributes().offset == vm::vec2f{-2, -3});
      }

      SECTION("does nothing if neither axis can be clearly chosen")
      {
        auto system =
          UvCoordSystem{createParallel(vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0})};
        const auto up = vm::normalize(vm::vec3d{1, -1, 0});
        system.translate(normal, up, right, offset);
        CHECK(system.uvAttributes().offset == vm::vec2f{0, 0});
      }
    }

    SECTION("flips the offset direction for a negative scale")
    {
      auto system = UvCoordSystem{createParallel(
        vm::vec3d{1, 0, 0}, vm::vec3d{0, 1, 0}, UvAttributes{{}, {-1, -1}, 0.0f})};
      system.translate(normal, vm::vec3d{0, 1, 0}, vm::vec3d{1, 0, 0}, offset);
      CHECK(system.uvAttributes().offset == vm::vec2f{2, 3});
    }
  }
}

TEST_CASE("ParallelUvCoordSystem")
{
  SECTION("createFromPoints")
  {
    const auto uvAttributes = UvAttributes{{1, 2}, {3, 4}, 45.0f};

    const auto point0 = vm::vec3d{0, 0, 0};
    const auto point1 = vm::vec3d{1, 0, 0};
    const auto point2 = vm::vec3d{0, 1, 0};

    SECTION("returns an orthonormal UV coordinate system with the given attributes")
    {
      const auto actual =
        ParallelUvCoordSystem::createFromPoints(point0, point1, point2, uvAttributes);
      REQUIRE(actual);
      CHECK(actual.value().uvAttributes() == uvAttributes);
      CHECK(vm::is_unit(actual.value().uAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_unit(actual.value().vAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_zero(
        vm::dot(actual.value().uAxis(), actual.value().vAxis()), vm::Cd::almost_zero()));
      CHECK(vm::is_zero(
        vm::dot(actual.value().uAxis(), actual.value().normal()), vm::Cd::almost_zero()));
      CHECK(vm::is_zero(
        vm::dot(actual.value().vAxis(), actual.value().normal()), vm::Cd::almost_zero()));
    }

    SECTION("rotates the axes CCW about the UV normal by the given angle in degrees")
    {
      // The face normal is -Z, so the unrotated axes are -X and -Y and the UV normal is
      // +Z.
      const auto actual = ParallelUvCoordSystem::createFromPoints(
                            point0, point1, point2, UvAttributes{{1, 2}, {3, 4}, 90.0f})
                          | kdl::value();
      CHECK(actual.uAxis() == vm::approx{vm::vec3d{0, -1, 0}});
      CHECK(actual.vAxis() == vm::approx{vm::vec3d{1, 0, 0}});
    }

    SECTION("returns an error if the points do not define a plane")
    {
      const auto degeneratePoint2 = vm::vec3d{2, 0, 0};
      CHECK(
        ParallelUvCoordSystem::createFromPoints(
          point0, point1, degeneratePoint2, uvAttributes)
        == Result<ParallelUvCoordSystem>{Error{"Face points do not define a plane"}});
    }
  }

  SECTION("createFromAxes")
  {
    const auto uvAttributes = UvAttributes{{1, 2}, {3, 4}, 45.0f};

    const auto uAxis = vm::vec3d{1, 0, 0};
    const auto vAxis = vm::vec3d{0, 1, 0};

    SECTION("returns the given axes and attributes unchanged")
    {
      const auto actual =
        ParallelUvCoordSystem::createFromAxes(uAxis, vAxis, uvAttributes);
      REQUIRE(actual);
      CHECK(actual.value().uAxis() == uAxis);
      CHECK(actual.value().vAxis() == vAxis);
      CHECK(actual.value().uvAttributes() == uvAttributes);
    }

    SECTION("accepts a scale of 0")
    {
      const auto zeroScale = UvAttributes{{0, 0}, {0, 0}, 0.0f};
      CHECK(ParallelUvCoordSystem::createFromAxes(uAxis, vAxis, zeroScale).is_success());
    }

    SECTION("rejects invalid input")
    {
      const auto nan = std::numeric_limits<float>::quiet_NaN();

      using T = std::tuple<vm::vec3d, vm::vec3d, UvAttributes, Error>;

      const auto [testUAxis, testVAxis, testUvAttributes, expectedError] =
        GENERATE_COPY(values<T>({
          // non-finite rotation
          {uAxis,
           vAxis,
           UvAttributes{{0, 0}, {1, 1}, nan},
           Error{"UV attributes are invalid"}},
          // parallel axes
          {uAxis,
           uAxis,
           uvAttributes,
           Error{"UV axes do not form an invertible coordinate system"}},
          // a zero axis
          {vm::vec3d{0, 0, 0},
           vAxis,
           uvAttributes,
           Error{"UV axes do not form an invertible coordinate system"}},
          // otherwise-fine axes, but a scale this large makes the resulting matrix
          // look singular under the fixed pivot threshold used to invert it
          {uAxis,
           vAxis,
           UvAttributes{{0, 0}, {1e30f, 1e30f}, 0.0f},
           Error{"UV coordinate system is not invertible"}},
        }));

      CAPTURE(testUAxis, testVAxis, testUvAttributes);
      CHECK(
        ParallelUvCoordSystem::createFromAxes(testUAxis, testVAxis, testUvAttributes)
        == Result<ParallelUvCoordSystem>{expectedError});
    }
  }

  SECTION("createFromParaxial")
  {
    SECTION("keeps the exact UV axes of rotations by multiples of 90 degrees")
    {
      for (const auto rotation : {0.0f, 90.0f, 180.0f, 270.0f})
      {
        CAPTURE(rotation);

        const auto paraxial =
          createParaxial({0, 0, 1}, UvAttributes{{}, {1, 1}, rotation});
        const auto parallel = ParallelUvCoordSystem::createFromParaxial(
          vm::vec3d{0, 0, 0},
          vm::vec3d{1, 0, 0},
          vm::vec3d{0, 1, 0},
          UvAttributes{{}, {1, 1}, rotation});
        REQUIRE(parallel);
        CHECK(parallel.value().uAxis() == paraxial.uAxis());
        CHECK(parallel.value().vAxis() == paraxial.vAxis());
      }
    }

    // https://github.com/TrenchBroom/TrenchBroom/issues/5594
    SECTION("keeps the exactly rotated UV axes of a small paraxial rotation")
    {
      const auto rotation = 2.0f;
      const auto radians = vm::to_radians(double(rotation));

      const auto parallel = ParallelUvCoordSystem::createFromParaxial(
        vm::vec3d{0, 0, 0},
        vm::vec3d{1, 0, 0},
        vm::vec3d{0, 1, 0},
        UvAttributes{{}, {1, 1}, rotation});
      REQUIRE(parallel);
      CHECK(
        parallel.value().uAxis()
        == vm::approx{vm::vec3d{std::cos(radians), std::sin(radians), 0}, 1e-12});
      CHECK(
        parallel.value().vAxis()
        == vm::approx{vm::vec3d{std::sin(radians), -std::cos(radians), 0}, 1e-12});
    }
  }
}

TEST_CASE("ParaxialUvCoordSystem")
{
  SECTION("createFromPoints")
  {
    const auto uvAttributes = UvAttributes{{1, 2}, {3, 4}, 45.0f};

    const auto point0 = vm::vec3d{0, 0, 0};
    const auto point1 = vm::vec3d{1, 0, 0};
    const auto point2 = vm::vec3d{0, 1, 0};

    SECTION("returns an orthonormal UV coordinate system with the given attributes")
    {
      const auto actual =
        ParaxialUvCoordSystem::createFromPoints(point0, point1, point2, uvAttributes);
      REQUIRE(actual);
      CHECK(actual.value().uvAttributes() == uvAttributes);
      CHECK(vm::is_unit(actual.value().uAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_unit(actual.value().vAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_zero(
        vm::dot(actual.value().uAxis(), actual.value().vAxis()), vm::Cd::almost_zero()));
    }

    SECTION("returns an error if the points do not define a plane")
    {
      const auto degeneratePoint2 = vm::vec3d{2, 0, 0};
      CHECK(
        ParaxialUvCoordSystem::createFromPoints(
          point0, point1, degeneratePoint2, uvAttributes)
        == Result<ParaxialUvCoordSystem>{Error{"Face points do not define a plane"}});
    }
  }

  SECTION("createFromNormal")
  {
    const auto uvAttributes = UvAttributes{{1, 2}, {3, 4}, 45.0f};

    const auto normal = vm::vec3d{0, 0, 1};

    SECTION("returns an orthonormal UV coordinate system with the given attributes")
    {
      const auto actual = ParaxialUvCoordSystem::createFromNormal(normal, uvAttributes);
      REQUIRE(actual);
      CHECK(actual.value().uvAttributes() == uvAttributes);
      CHECK(vm::is_unit(actual.value().uAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_unit(actual.value().vAxis(), vm::Cd::almost_zero()));
      CHECK(vm::is_zero(
        vm::dot(actual.value().uAxis(), actual.value().vAxis()), vm::Cd::almost_zero()));
    }

    SECTION("accepts a scale of 0")
    {
      const auto zeroScale = UvAttributes{{0, 0}, {0, 0}, 0.0f};
      CHECK(ParaxialUvCoordSystem::createFromNormal(normal, zeroScale).is_success());
    }

    SECTION("returns exact UV axes for rotations by multiples of 90 degrees")
    {
      using T = std::tuple<float, vm::vec3d, vm::vec3d>;

      const auto [rotation, expectedUAxis, expectedVAxis] = GENERATE(values<T>({
        {0.0f, {1, 0, 0}, {0, -1, 0}},
        {90.0f, {0, 1, 0}, {1, 0, 0}},
        {180.0f, {-1, 0, 0}, {0, 1, 0}},
        {270.0f, {0, -1, 0}, {-1, 0, 0}},
        {-90.0f, {0, -1, 0}, {-1, 0, 0}},
        {360.0f, {1, 0, 0}, {0, -1, 0}},
      }));

      CAPTURE(rotation);
      const auto actual = createParaxial(normal, UvAttributes{{}, {1, 1}, rotation});
      CHECK(actual.uAxis() == expectedUAxis);
      CHECK(actual.vAxis() == expectedVAxis);
    }

    // https://github.com/TrenchBroom/TrenchBroom/issues/5594
    SECTION("returns exactly rotated unit UV axes for small rotations")
    {
      const auto rotation = GENERATE(2.0f, 0.5f, 88.0f, 359.0f);
      CAPTURE(rotation);

      const auto radians = vm::to_radians(double(rotation));
      const auto actual = createParaxial(normal, UvAttributes{{}, {1, 1}, rotation});
      CHECK(
        actual.uAxis()
        == vm::approx{vm::vec3d{std::cos(radians), std::sin(radians), 0}, 1e-12});
      CHECK(
        actual.vAxis()
        == vm::approx{vm::vec3d{std::sin(radians), -std::cos(radians), 0}, 1e-12});
    }

    SECTION("rejects invalid input")
    {
      const auto nan = std::numeric_limits<float>::quiet_NaN();

      using T = std::tuple<UvAttributes, Error>;

      const auto [testUvAttributes, expectedError] = GENERATE_COPY(values<T>({
        // non-finite offset
        {UvAttributes{{nan, 0}, {1, 1}, 0.0f}, Error{"UV attributes are invalid"}},
        // otherwise-fine axes (Paraxial axes are always orthonormal), but a scale this
        // large makes the resulting matrix look singular under the fixed pivot
        // threshold used to invert it
        {UvAttributes{{0, 0}, {1e30f, 1e30f}, 0.0f},
         Error{"UV coordinate system is not invertible"}},
      }));

      CAPTURE(testUvAttributes);
      CHECK(
        ParaxialUvCoordSystem::createFromNormal(normal, testUvAttributes)
        == Result<ParaxialUvCoordSystem>{expectedError});
    }
  }

  SECTION("createFromParallel")
  {
    const auto uvCoords = [](const auto& system, const vm::vec3d& point) {
      const auto& uvAttributes = system.uvAttributes();
      return computeUvCoords(point, system.uAxis(), system.vAxis(), uvAttributes.scale)
             + uvAttributes.offset;
    };

    SECTION("keeps the UVs of Valve axes that match a paraxial projection")
    {
      // a floor, a wall and an oblique face, each through the origin
      using T = std::tuple<vm::vec3d, vm::vec3d>;
      const auto [point1, point2] = GENERATE(values<T>({
        {{64, 0, 0}, {0, 64, 0}},
        {{0, 64, 0}, {0, 0, 64}},
        {{64, -32, 0}, {0, 48, -32}},
      }));
      const auto point0 = vm::vec3d{0, 0, 0};
      const auto rotation = GENERATE(0.0f, 30.0f, 90.0f, 180.0f, 270.0f);
      const auto scale = GENERATE(vm::vec2f{1, 1}, vm::vec2f{0.5f, 2}, vm::vec2f{-1, 1});
      CAPTURE(point1, point2, rotation, scale);

      const auto uvAttributes = UvAttributes{{13, -7}, scale, rotation};
      const auto parallel =
        ParallelUvCoordSystem::createFromParaxial(point0, point1, point2, uvAttributes)
        | kdl::value();
      const auto paraxial = ParaxialUvCoordSystem::createFromParallel(
        point0,
        point1,
        point2,
        parallel.uvAttributes(),
        parallel.uAxis(),
        parallel.vAxis());
      REQUIRE(paraxial);

      // The UVs are an affine function of the position on the face, so if they match at
      // three points that are not on one line, they match everywhere on the face. These
      // are not the face points, so the check doesn't only look at what the conversion
      // was given.
      for (const auto& point : {
             point1 + point2,
             2.0 * point1 - point2,
             3.0 * point2 - point1,
           })
      {
        CAPTURE(point);
        CHECK(
          uvCoords(paraxial.value(), point)
          == vm::approx{uvCoords(parallel, point), 1e-3f});
      }
    }

    SECTION("keeps Valve axes that are sheared too little to be detected as sheared")
    {
      // The shear check only removes shear over 0.001, so this V axis keeps its shear.
      // The small scale makes the entries of the UV matrix large, so that none of the
      // scale sign combinations rebuilds it to within 0.001.
      const auto vAxis = vm::normalize(vm::vec3d{0.0009, -1, 0});
      const auto parallel =
        createParallel({1, 0, 0}, vAxis, {{16, 8}, {0.25f, 0.25f}, 0.0f});

      const auto paraxial = ParaxialUvCoordSystem::createFromParallel(
        {0, 0, 0},
        {64, 0, 0},
        {0, 64, 0},
        parallel.uvAttributes(),
        parallel.uAxis(),
        parallel.vAxis());
      REQUIRE(paraxial);

      // A paraxial projection can't hold the shear, so the UVs drift apart away from the
      // first face point. These points are near it, not on one line, and not face points.
      for (const auto& point : {
             vm::vec3d{8, -4, 0},
             vm::vec3d{-6, 10, 0},
             vm::vec3d{10, 8, 0},
           })
      {
        CAPTURE(point);
        CHECK(
          uvCoords(paraxial.value(), point)
          == vm::approx{uvCoords(parallel, point), 0.05f});
      }
    }

    SECTION("keeps the UVs when the face points are far from each other")
    {
      // the face points of a thin wall in a real map, 20,000 units apart
      const auto point0 = vm::vec3d{-577.765076, -21112.710938, -247};
      const auto point1 = vm::vec3d{-577.765076, -1382.119019, -247};
      const auto point2 = vm::vec3d{-572.221741, -1381.817871, -247};
      const auto parallel =
        createParallel({1, 0, 0}, {0, -1, 0}, {{66, 62}, {1, 1}, 0.0f});

      const auto paraxial = ParaxialUvCoordSystem::createFromParallel(
        point0,
        point1,
        point2,
        parallel.uvAttributes(),
        parallel.uAxis(),
        parallel.vAxis());
      REQUIRE(paraxial);

      // the Valve axes are paraxial, so the rotation must come out as an exact multiple
      // of 90 degrees; the compilers use it as saved
      CHECK(
        std::remainder(double(paraxial.value().uvAttributes().rotation), 90.0) == 0.0);

      // the corners of the face in that map
      for (const auto& point : {
             vm::vec3d{-578, -510, -247},
             vm::vec3d{-571.986816, -510, -247},
             vm::vec3d{-578, -1024, -247},
             vm::vec3d{-571.986816, -1024, -247},
           })
      {
        CAPTURE(point);
        CHECK(
          uvCoords(paraxial.value(), point)
          == vm::approx{uvCoords(parallel, point), 1e-3f});
      }
    }

    SECTION("converts Valve axes with very large scales")
    {
      // a random Valve face that crashed the conversion
      const auto parallel = createParallel(
        {0, -0.664198, -0.7475567},
        {0, -0.7475567, 0.664198},
        {{-1902.109f, 1178.575f}, {60095.46f, 61598.27f}, 39.49566f});
      const auto point0 = vm::vec3d{-3672.736, -7316.874, 200.2773};
      const auto point1 = vm::vec3d{-3672.736, -7427.56, 33.50132};
      const auto point2 = vm::vec3d{-3672.736, -7314.873, 198.9493};
      const auto a = point1 - point0;
      const auto b = point2 - point0;

      const auto paraxial = ParaxialUvCoordSystem::createFromParallel(
        point0,
        point1,
        point2,
        parallel.uvAttributes(),
        parallel.uAxis(),
        parallel.vAxis());
      REQUIRE(paraxial);

      // three points on the face that are not on one line and not face points
      for (const auto& point : {
             point0 + a + b,
             point0 + 2.0 * a - b,
             point0 + 3.0 * b - a,
           })
      {
        CAPTURE(point);
        CHECK(
          uvCoords(paraxial.value(), point)
          == vm::approx{uvCoords(parallel, point), 1e-3f});
      }
    }
  }

  SECTION("transform")
  {
    // moves a floor 16 units along X with alignment lock on
    const auto moveWithAlignmentLock = [](ParaxialUvCoordSystem& system) {
      const auto boundary = vm::plane3d{0.0, vm::vec3d{0, 0, 1}};
      const auto transformation = vm::translation_matrix(vm::vec3d{16, 0, 0});
      system.transform(
        boundary, boundary, transformation, vm::vec2f{64, 64}, true, vm::vec3d{0, 0, 0});
    };

    SECTION("does not produce a zero scale for a lock-textured translation")
    {
      // this face's UV attributes already carry pathological offset/scale magnitudes;
      // translating it further reunds the resulting V scale down to exactly 0
      auto system = createParaxial(
        vm::vec3d{0, 1, 0},
        UvAttributes{
          {-43460.609375f, -11065997.0f},
          {0.018230000510811806f, -0.00062000000616535544f},
          97.126823425292969f});

      const auto oldBoundary = vm::plane3d{-1960.0, vm::vec3d{0, 1, 0}};
      const auto newBoundary = vm::plane3d{-1960.0, vm::vec3d{0, 1, 0}};
      const auto transformation = vm::translation_matrix(vm::vec3d{16, 0, 0});
      const auto invariant = vm::vec3d{-6887.666666666667, -1960.0, -59.333333333333336};

      system.transform(
        oldBoundary, newBoundary, transformation, vm::vec2f{1, 1}, true, invariant);

      CHECK(!vm::is_zero(system.uvAttributes().scale.x(), vm::Cf::almost_zero()));
      CHECK(vm::is_zero(system.uvAttributes().scale.y(), vm::Cf::almost_zero()));
    }

    SECTION("keeps the rotation and scale for a lock-textured translation")
    {
      const auto rotation = GENERATE(0.0f, 90.0f, 180.0f, 270.0f, 30.0f, 45.0f);
      CAPTURE(rotation);

      auto system =
        createParaxial(vm::vec3d{0, 0, 1}, UvAttributes{{}, {1, 1}, rotation});

      moveWithAlignmentLock(system);

      CHECK(system.uvAttributes().rotation == vm::approx{rotation, 1e-4f});
      CHECK(system.uvAttributes().scale == vm::approx{vm::vec2f{1, 1}, 1e-6f});
    }

    // https://github.com/TrenchBroom/TrenchBroom/issues/5594
    SECTION("keeps a small rotation and the scale for a lock-textured translation")
    {
      const auto rotation = GENERATE(2.0f, 88.0f, 92.0f, 359.0f);
      CAPTURE(rotation);

      auto system =
        createParaxial(vm::vec3d{0, 0, 1}, UvAttributes{{}, {1, 1}, rotation});

      moveWithAlignmentLock(system);

      CHECK(system.uvAttributes().rotation == vm::approx{rotation, 1e-4f});
      CHECK(system.uvAttributes().scale == vm::approx{vm::vec2f{1, 1}, 1e-6f});
    }

    SECTION(
      "keeps a rotation very close to a multiple of 90 degrees for a lock-textured "
      "translation")
    {
      const auto rotation = GENERATE(0.05f, 90.01f, 179.988f);
      CAPTURE(rotation);

      auto system =
        createParaxial(vm::vec3d{0, 0, 1}, UvAttributes{{}, {1, 1}, rotation});

      moveWithAlignmentLock(system);

      CHECK(system.uvAttributes().rotation == vm::approx{rotation, 1e-4f});
    }

    SECTION("keeps whole-degree rotations exact for a lock-textured translation")
    {
      const auto rotation = GENERATE(3.0f, 15.0f, 30.0f, 2.0f, 359.0f);
      CAPTURE(rotation);

      auto system =
        createParaxial(vm::vec3d{0, 0, 1}, UvAttributes{{}, {1, 1}, rotation});

      moveWithAlignmentLock(system);

      CHECK(system.uvAttributes().rotation == rotation);
    }
  }
}

} // namespace tb::mdl
