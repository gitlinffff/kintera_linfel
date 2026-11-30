// Internal TV-equilibrium helpers (src/thermo/equilibrate_tv.h, tv_detail):
// closed form vs bracketed Newton, mass action, reaction invariants, several
// reactions, failure, refusal and the Cholesky solve. The public per-cell
// entry point is not tested here (it waits for the agreed signature).
#include <gtest/gtest.h>
#include <kintera/thermo/equilibrate_tv.h>

#include <cmath>
#include <vector>

using namespace kintera::tv_detail;

namespace {

constexpr double kTol = 1e-14;

// the bench deck: species {He, H2, H}, reaction H2 <=> 2 H (stoich 0, -1, 2)
double const kDeck[3] = {0., -1., 2.};
double const kNH = 1.6667, kNHe = 0.16667, kR = 8.31446261815324;

double deck_lnkc(double T) {  // antoine of bench/h2diss/h2h_he.yaml, ln Pa
  double A = -16.5081225212, B = -24645.6495176250, C = 39.2167379510;
  double lnK = std::log(1e5) + (A - B / (T + C)) * std::log(10.);
  return log_kc(lnK, kDeck, 3, 1, 0, std::log(kR * T));
}

double max_rel(double const* a, double const* b, int n) {
  double m = 0.;
  for (int i = 0; i < n; ++i) {
    double r = std::fabs(a[i] - b[i]) / std::fabs(b[i]);
    if (r > m) m = r;
  }
  return m;
}

}  // namespace

TEST(EquilibrateTVHelpers, DeckClosedFormMatchesBracketedNewton) {
  double worst = 0., worst_f = 0., worst_h = 0.;
  for (double T = 1500.; T <= 6000.; T += 37.5)
    for (double lc = -2.; lc <= 4.; lc += 0.05) {
      double c = std::pow(10., lc);
      double c0[3] = {kNHe * c, kNH / 2 * c, 0.};
      double lnkc = deck_lnkc(T);
      double cf[3], cn[3], work[3];
      int ia, ib;
      ASSERT_TRUE(is_dimer(kDeck, 3, 1, 0, &ia, &ib));
      ASSERT_EQ(dimer_closed_form(c0, kDeck, 3, 1, 0, ia, ib, lnkc, cf), 0);
      int st =
          one_reaction_newton(c0, kDeck, 3, 1, 0, lnkc, cn, work, 200, kTol);
      ASSERT_GE(st, 0) << T << " " << c;
      worst = std::fmax(worst, max_rel(cf, cn, 3));
      worst_f =
          std::fmax(worst_f, std::fabs(residual(cf, kDeck, 3, 1, 0, lnkc)));
      // H atoms: 2 c_H2 + c_H = nH c
      worst_h = std::fmax(worst_h,
                          std::fabs(2 * cf[1] + cf[2] - kNH * c) / (kNH * c));
      EXPECT_EQ(cf[0], c0[0]);  // spectator untouched
    }
  EXPECT_LE(worst, 1e-12);
  EXPECT_LE(worst_f, 1e-13);
  EXPECT_LE(worst_h, 1e-14);  // the python element bound
}

TEST(EquilibrateTVHelpers, ClosedFormSurvivesExtremeKc) {
  // nearly full association (cold) and dissociation (hot) without overflow
  for (double lnkc : {-700., -200., 0., 200., 700., 1400.}) {
    double c0[3] = {0.1, 1., 0.};
    double c[3];
    ASSERT_EQ(dimer_closed_form(c0, kDeck, 3, 1, 0, 1, 2, lnkc, c), 0);
    EXPECT_TRUE(std::isfinite(c[1]) && std::isfinite(c[2])) << lnkc;
    EXPECT_NEAR((2 * c[1] + c[2]) / 2., 1., 1e-15) << lnkc;
  }
}

TEST(EquilibrateTVHelpers, CubicUsesNewton) {
  // H3 <=> 3 H (not a quadratic): the generic path, any start inside the
  // bracket
  double const s[3] = {0., -1., 3.};
  int ia, ib;
  EXPECT_FALSE(is_dimer(s, 3, 1, 0, &ia, &ib));
  for (double lnkc : {-40., -10., 0., 10., 40.})
    for (double h : {0., 0.1, 2.}) {
      double c0[3] = {0.1, 0.5, h};
      double c[3], work[3];
      int st = one_reaction(c0, s, 3, 1, 0, lnkc, c, work, 200, kTol);
      ASSERT_GE(st, 0) << lnkc << " " << h;
      EXPECT_LE(std::fabs(residual(c, s, 3, 1, 0, lnkc)), kTol);
      EXPECT_NEAR((3 * c[1] + c[2]) / (3 * c0[1] + c0[2]), 1., 1e-15);
      EXPECT_GT(c[1], 0.);
      EXPECT_GT(c[2], 0.);
    }
}

TEST(EquilibrateTVHelpers, TwoDecoupledReactionsEqualSingleSolves) {
  // {He, H2, H, N2, N}: H2 <=> 2 H, N2 <=> 2 N (row-major [species x reaction])
  double const s[10] = {0., 0., -1., 0., 2., 0., 0., -1., 0., 2.};
  double const sh[5] = {0., -1., 2., 0., 0.}, sn[5] = {0., 0., 0., -1., 2.};
  for (double lnkh : {-5., 3., 10.})
    for (double lnkn : {-20., 0., 50.}) {
      double c0[5] = {0.1, 0.25, 0.25, 0.25, 0.25};
      double lnkc[2] = {lnkh, lnkn};
      std::vector<double> work(many_work_size(5, 2));
      double c[5];
      int st = many_reactions(c0, s, 5, 2, lnkc, c, work.data(), 50, 200, kTol);
      ASSERT_GE(st, 0);
      double ch[5], cn[5], w[5];
      ASSERT_GE(one_reaction(c0, sh, 5, 1, 0, lnkh, ch, w, 200, kTol), 0);
      ASSERT_GE(one_reaction(ch, sn, 5, 1, 0, lnkn, cn, w, 200, kTol), 0);
      EXPECT_LE(max_rel(c, cn, 5), 1e-12) << lnkh << " " << lnkn;
    }
}

TEST(EquilibrateTVHelpers, CoupledReactionsConverge) {
  // {H2, H, H3}: H2 <=> 2 H and H3 <=> H2 + H share species
  double const s[6] = {-1., 1., 2., 1., 0., -1.};
  double c0[3] = {1., 0.1, 0.2};
  double lnkc[2] = {-2., 1.};
  std::vector<double> work(many_work_size(3, 2));
  double c[3];
  int st = many_reactions(c0, s, 3, 2, lnkc, c, work.data(), 200, 200, kTol);
  ASSERT_GE(st, 0);
  for (int j = 0; j < 2; ++j)
    EXPECT_LE(std::fabs(residual(c, s, 3, 2, j, lnkc[j])), kTol);
  // H atoms: 2 H2 + H + 3 H3
  EXPECT_NEAR(2 * c[0] + c[1] + 3 * c[2], 2 * c0[0] + c0[1] + 3 * c0[2], 1e-14);
}

TEST(EquilibrateTVHelpers, EmptyBracketFailsAndLeavesOutputUntouched) {
  double c0[3] = {1., 0., 0.};  // no H at all
  double c[3] = {7., 7., 7.}, work[3];
  EXPECT_EQ(one_reaction(c0, kDeck, 3, 1, 0, 0., c, work, 200, kTol),
            kEmptyBracket);
  EXPECT_EQ(c[0], 7.);
  EXPECT_EQ(c[1], 7.);
  EXPECT_EQ(c[2], 7.);
  double nan = std::nan("");
  double c1[3] = {1., 1., 0.};
  EXPECT_EQ(one_reaction_newton(c1, kDeck, 3, 1, 0, nan, c, work, 200, kTol),
            kBadInput);
  EXPECT_EQ(c[1], 7.);
}

TEST(EquilibrateTVHelpers, CondensedSpeciesAreRefused) {
  // {dry, H2O, H2O(l)}, H2O <=> H2O(l); ngas = 2
  double const s[3] = {0., -1., 1.};
  EXPECT_FALSE(gas_only(s, 3, 1, 2));
  EXPECT_TRUE(gas_only(kDeck, 3, 1, 3));
}

TEST(EquilibrateTVHelpers, CholeskySolve) {
  double a[9] = {4., 2., 0.6, 2., 5., 1., 0.6, 1., 3.};
  double x[3] = {1., -2., 0.5};
  double b[3];
  for (int i = 0; i < 3; ++i) {
    b[i] = 0.;
    for (int k = 0; k < 3; ++k) b[i] += a[i * 3 + k] * x[k];
  }
  ASSERT_TRUE(cholesky_solve(a, b, 3));
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(b[i], x[i], 1e-14);
  double singular[4] = {1., 1., 1., 1.}, r[2] = {1., 1.};
  EXPECT_FALSE(cholesky_solve(singular, r, 2));
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
