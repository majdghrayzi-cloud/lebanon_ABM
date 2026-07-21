"""
==============================================================================
Agent-Based Model: Lebanon's Electricity Crisis
==============================================================================

Research Question:
    How do social networks, income inequality, and generator cartel pricing
    interact to create adoption tipping points, vulnerability traps, and
    emergent energy inequality in Lebanon's fragmented electricity system?

Key Non-Obvious Dynamics Modeled:
    1. Social contagion  - neighbors adopting solar lowers YOUR perceived risk
    2. Generator pricing feedback - cartels adjust prices based on demand
    3. Middle-income trap - too rich for coping, too poor for solar
    4. Tipping points - critical mass thresholds for solar adoption cascades
    5. Energy poverty metrics - who gets left behind and why

Author: Majd Ghraizy
Date: June 2026
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os

# --------------------------- Random Seed ------------------------------------
np.random.seed(42)


# ===============================================================================
# CENTRALIZED MODEL PARAMETERS
# ===============================================================================
# Every "magic number" in the model lives here. This allows:
#   1. Calibration: plug in empirical data when available
#   2. Sensitivity analysis: sweep parameter ranges to test robustness
# ===============================================================================

@dataclass
class ModelParameters:
    """
    All tunable parameters for the Lebanon Electricity ABM.
    
    Organized by subsystem for clarity. Default values represent
    our current best estimates; replace with empirical data for
    calibration or vary systematically for sensitivity analysis.
    """

    # ------------------------------------------------------------------
    # EDL (State Utility) Parameters
    # ------------------------------------------------------------------
    edl_price_per_kwh: float = 0.035          # USD/kWh (heavily subsidized)
    edl_base_hours: float = 3.0               # average hours/day of supply
    edl_volatility: float = 0.3               # daily noise in hours
    edl_seasonal_amplitude: float = 0.5       # summer stress swing (hours)
    edl_seasonal_period: float = 365.0        # days per seasonal cycle
    edl_trend: float = -0.5                   # annual change in hours (neg = deteriorating)

    # ------------------------------------------------------------------
    # Private Generator (Cartel) Parameters
    # ------------------------------------------------------------------
    gen_base_price: float = 0.40              # USD/kWh baseline (MoEW circulars: $0.37-$0.50)
    gen_base_hours: float = 21.0              # max hours generator can provide
    gen_fuel_volatility: float = 0.05         # daily fuel price noise
    gen_fixed_cost_per_kwh: float = 0.12      # fixed cost component per kWh
    gen_variable_cost_per_kwh: float = 0.18   # fuel/variable cost per kWh
    gen_demand_floor: float = 0.05            # minimum demand_ratio before division
    gen_captive_markup_base: float = 1.0      # baseline markup multiplier
    gen_captive_markup_slope: float = 1.0    # cartel greed: monopoly operators aggressively squeeze captive customers
    gen_price_floor: float = 0.15             # minimum possible price USD/kWh
    gen_price_ceiling: float = 3.0            # maximum possible price USD/kWh
    gen_regulated_cap: float = 0.47           # MoEW official tariff cap (June 2026 circular: 41,973 LBP/kWh)
    gen_overcharge_multiplier: float = 1.70    # enforcement gap: cartels charge ~70% above legal cap
    gen_fixed_monthly_fee: float = 12.0       # flat ishtirak subscription fee USD/month
    gen_hours_noise: float = 0.5              # daily noise in generator hours
    gen_hours_min: float = 18.0               # minimum generator hours/day
    gen_hours_max: float = 24.0               # maximum generator hours/day

    # ------------------------------------------------------------------
    # Solar Panel Parameters
    # ------------------------------------------------------------------
    solar_install_cost: float = 3000.0        # USD for base 8 kWh system
    solar_base_kwh_per_day: float = 8.0       # base peak daily output
    solar_battery_capacity: float = 5.0       # base kWh battery storage
    solar_degradation_rate: float = 0.005     # annual efficiency loss fraction
    solar_monthly_maintenance: float = 5.0    # USD/month
    solar_lifespan_years: float = 25.0        # amortization period (industry standard: 25-30 yrs)
    solar_target_coverage: float = 0.80       # fraction of demand system targets
    solar_seasonal_base: float = 0.8          # minimum seasonal output fraction
    solar_seasonal_amplitude: float = 0.2     # seasonal swing in output
    solar_seasonal_phase: float = 80.0        # day offset for peak (summer)
    solar_weather_min: float = 0.6            # worst cloud cover fraction
    solar_weather_max: float = 1.0            # best weather fraction

    # ------------------------------------------------------------------
    # Household Demand Parameters
    # ------------------------------------------------------------------
    demand_base_kwh: float = 5.0              # minimum kWh/day for any household
    demand_income_factor: float = 5.0         # kWh per $1000/month income
    demand_income_divisor: float = 1000.0     # income normalization
    demand_noise_std: float = 1.0             # random variation in demand
    demand_ceiling_kwh: float = 25.0          # max kWh/day (even wealthy villas cap out)
    savings_multiplier_low: float = 0.5       # min initial savings (months of income)
    savings_multiplier_high: float = 6.0      # max initial savings (months of income)
    other_expenses_fraction: float = 0.6      # fraction of income for non-energy costs

    # Solar eligibility (not everyone can install: renters, apartments, no roof)
    # 88% urbanization (UN-Habitat) + ~50% tenancy (UNDP 2008) + co-owner consent (LCEC)
    solar_eligibility_fraction: float = 0.35  # ~35% of households can install rooftop solar

    # ------------------------------------------------------------------
    # Behavioral Parameters (Beta distribution shape params)
    # ------------------------------------------------------------------
    risk_aversion_alpha: float = 2.0          # beta distribution alpha
    risk_aversion_beta: float = 5.0           # beta distribution beta
    env_awareness_alpha: float = 2.0
    env_awareness_beta: float = 5.0
    social_susceptibility_alpha: float = 3.0
    social_susceptibility_beta: float = 3.0
    patience_min: float = 0.5                 # min payback tolerance (years)
    patience_max: float = 3.0                 # max payback tolerance (years)
    trust_alpha: float = 2.0
    trust_beta: float = 5.0

    # ------------------------------------------------------------------
    # Solar Adoption Decision Parameters
    # ------------------------------------------------------------------
    # Class-specific savings thresholds (fraction of install cost needed)
    adopt_savings_threshold_high: float = 0.3        # rich need 30% of cost
    adopt_savings_threshold_upper_mid: float = 0.5   # upper-mid need 50%
    adopt_savings_threshold_middle: float = 0.7      # middle need 70%
    adopt_savings_threshold_lower_mid: float = 0.8   # lower-mid need 80%

    # Class-specific adoption friction (monthly probability multiplier)
    adopt_friction_high: float = 0.15         # rich adopt easily
    adopt_friction_upper_mid: float = 0.15    # upper-mid act once decided
    adopt_friction_middle: float = 0.08       # moderate — crisis accelerates
    adopt_friction_lower_mid: float = 0.009   # nearly impossible

    # Projected cost reduction from solar (fraction of gen cost saved)
    adopt_gen_cost_reduction: float = 0.5     # assumed remaining gen cost fraction
    adopt_payback_tolerance_multiplier: float = 3.0  # patience * this = max payback

    # Financial score sigmoid
    adopt_financial_max_payback: float = 10.0        # years for score to reach 0

    # Social influence sigmoid
    adopt_social_steepness: float = 10.0      # steepness of social contagion sigmoid
    adopt_social_midpoint: float = 0.3        # neighbor fraction where influence kicks in

    # Adoption utility weights
    adopt_weight_financial: float = 0.50
    adopt_weight_social: float = 0.25
    adopt_weight_dissatisfaction: float = 0.15
    adopt_weight_burden: float = 0.05
    adopt_weight_environmental: float = 0.05

    # Adoption burden push
    adopt_burden_threshold: float = 0.1       # burden above this pushes adoption
    adopt_burden_scale: float = 2.0           # scaling factor for burden push

    # Environmental motivation scaling
    adopt_env_scale: float = 0.3

    # Trust barrier scaling
    adopt_trust_scale: float = 0.3

    # Final adoption probability sigmoid
    adopt_decision_steepness: float = 8.0     # steepness of adoption sigmoid
    adopt_decision_midpoint: float = 0.35     # utility threshold for 50% adoption

    # Solar down payment fraction
    solar_down_payment: float = 0.5           # fraction of cost paid upfront

    # ------------------------------------------------------------------
    # Generator Dropout Parameters
    # ------------------------------------------------------------------
    # Pain threshold: burden ratio triggering rationing/dropout
    dropout_pain_threshold: float = 0.20      # 20% of income
    dropout_middle_threshold: float = 0.30    # 30% for middle class (they hold on)

    # Rationing levels (fraction of base demand kept)
    rationing_level_low: float = 0.15         # survival-level: lightbulb only
    rationing_level_lower_mid: float = 0.30   # bare minimum: fridge + lightbulb
    rationing_level_middle: float = 0.30      # amp downgrade: fridge + wifi + fan

    # Extreme exit (low income, already rationing and still too expensive)
    dropout_extreme_burden: float = 0.50      # 50% of income even at rationed level
    dropout_extreme_probability: float = 0.15 # daily chance of final exit

    # Middle class dropout probability (only after rationing fails)
    dropout_middle_probability: float = 0.01  # 1% daily - extremely resistant

    # Solar adopter voluntary dropout
    dropout_solar_burden_threshold: float = 0.05  # gen cost ratio trigger
    dropout_solar_satisfaction_threshold: float = 0.7  # min satisfaction to leave
    dropout_solar_probability: float = 0.08       # daily chance

    # ------------------------------------------------------------------
    # Network Parameters
    # ------------------------------------------------------------------
    network_type: str = 'small_world'
    network_neighbors_k: int = 6              # connections per household
    network_rewire_probability: float = 0.1   # long-range connection probability
    network_clustered_connections: int = 8     # connections for clustered network
    network_random_min: int = 3               # min connections for random
    network_random_max: int = 8               # max connections for random

    # ------------------------------------------------------------------
    # Population Parameters
    # ------------------------------------------------------------------
    n_households: int = 500
    n_neighborhoods: int = 10
    n_days: int = 365 * 6                    # simulation duration

    # Income distribution (Lebanon — high inequality)
    income_dist_low: float = 0.30
    income_dist_lower_mid: float = 0.25
    income_dist_middle: float = 0.20
    income_dist_upper_mid: float = 0.15
    income_dist_high: float = 0.10

    # Income bracket ranges (USD/month)
    income_range_low: tuple = (200, 500)
    income_range_lower_mid: tuple = (500, 1000)
    income_range_middle: tuple = (1000, 2000)
    income_range_upper_mid: tuple = (2000, 4000)
    income_range_high: tuple = (4000, 10000)

    # Initial solar early adopters (fraction of high-income)
    initial_solar_fraction_high: float = 0.08

    # ------------------------------------------------------------------
    # Decision Timing
    # ------------------------------------------------------------------
    solar_decision_interval: int = 30         # days between solar evaluations
    energy_poverty_threshold: float = 0.10    # burden > 10% = energy poverty

    def get_income_distribution(self):
        """Return income distribution as dict."""
        return {
            'low': self.income_dist_low,
            'lower_mid': self.income_dist_lower_mid,
            'middle': self.income_dist_middle,
            'upper_mid': self.income_dist_upper_mid,
            'high': self.income_dist_high,
        }

    def get_income_ranges(self):
        """Return income bracket ranges as dict."""
        return {
            'low': self.income_range_low,
            'lower_mid': self.income_range_lower_mid,
            'middle': self.income_range_middle,
            'upper_mid': self.income_range_upper_mid,
            'high': self.income_range_high,
        }

    def get_adoption_friction(self):
        """Return class-specific adoption friction as dict."""
        return {
            'high': self.adopt_friction_high,
            'upper_mid': self.adopt_friction_upper_mid,
            'middle': self.adopt_friction_middle,
            'lower_mid': self.adopt_friction_lower_mid,
        }

    def get_savings_thresholds(self):
        """Return class-specific savings thresholds as dict."""
        return {
            'high': self.adopt_savings_threshold_high,
            'upper_mid': self.adopt_savings_threshold_upper_mid,
            'middle': self.adopt_savings_threshold_middle,
            'lower_mid': self.adopt_savings_threshold_lower_mid,
        }


# ===============================================================================
# ENERGY SOURCE CLASSES
# ===============================================================================

class EDL:
    """
    Electricite du Liban - the state utility.
    Very cheap (subsidized) but extremely unreliable.
    Hours fluctuate and can deteriorate over time.
    """
    def __init__(self, params: ModelParameters):
        self.name = "EDL"
        self.params = params
        self.price_per_kwh = params.edl_price_per_kwh
        self.base_hours = params.edl_base_hours
        self.volatility = params.edl_volatility
        self.current_hours = params.edl_base_hours
        self.reliability_trend = params.edl_trend

    def step(self, t):
        """Update daily availability with trend and noise."""
        p = self.params
        seasonal = p.edl_seasonal_amplitude * np.sin(2 * np.pi * t / p.edl_seasonal_period)
        noise = np.random.normal(0, self.volatility)
        trend = self.reliability_trend * (t / p.edl_seasonal_period)
        self.current_hours = np.clip(
            self.base_hours + seasonal + noise + trend, 0, 24
        )
        return self.current_hours

    def get_cost(self, kwh_needed):
        """Cost for a given consumption."""
        return kwh_needed * self.price_per_kwh


class PrivateGenerator:
    """
    Neighborhood diesel generator - the informal market.
    Fills the gap left by EDL. Price is set by local cartels and responds
    to demand pressure (this is key for emergent dynamics).
    """
    def __init__(self, params: ModelParameters):
        self.name = "Generator"
        self.params = params
        self.base_price = params.gen_base_price
        self.current_price = params.gen_base_price
        self.base_hours = params.gen_base_hours
        self.fuel_volatility = params.gen_fuel_volatility
        self.demand_ratio = 1.0
        self.current_hours = params.gen_base_hours

    def step(self, t, demand_ratio):
        """
        CARTEL DEATH SPIRAL pricing model.
        
        Generator owners have large fixed costs (diesel purchase, maintenance,
        bribes, generator lease). When subscribers leave, those fixed costs
        get divided among fewer people -> price per person goes UP.
        
        This creates a vicious feedback loop:
          Rich leave for solar -> price goes up -> poor can't afford it ->
          poor drop out -> even fewer subscribers -> price goes up MORE ->
          middle class is squeezed hardest.
        """
        p = self.params
        self.demand_ratio = demand_ratio

        # Fuel price fluctuation (linked to global diesel markets)
        fuel_shock = np.random.normal(0, self.fuel_volatility)

        # CARTEL DEATH SPIRAL PRICING
        # Fixed costs that must be covered regardless of subscriber count
        fixed_component = p.gen_fixed_cost_per_kwh / max(demand_ratio, p.gen_demand_floor)
        # Cartel greed: generators add margin when they sense captive desperation
        captive_markup = p.gen_captive_markup_base + p.gen_captive_markup_slope * (1.0 - demand_ratio)
        self.current_price = (fixed_component + p.gen_variable_cost_per_kwh) * captive_markup + fuel_shock

        # Price floor and ceiling (internal math)
        self.current_price = np.clip(self.current_price, p.gen_price_floor, p.gen_price_ceiling)

        # MoEW REGULATORY CAP + ENFORCEMENT GAP:
        # The Ministry of Energy publishes a monthly tariff circular ($0.47/kWh
        # as of June 2026). However, due to weak enforcement, cartels routinely
        # overcharge. Documented cases show bills dropping 70% after meters
        # were installed, implying ~1.7x overcharge is the norm.
        # Effective cap = official rate × overcharge multiplier
        effective_cap = p.gen_regulated_cap * p.gen_overcharge_multiplier
        self.current_price = min(self.current_price, effective_cap)

        # Hours provided (reliable as long as diesel available)
        self.current_hours = np.clip(
            self.base_hours + np.random.normal(0, p.gen_hours_noise),
            p.gen_hours_min, p.gen_hours_max
        )
        return self.current_hours

    def get_cost(self, kwh_needed):
        return kwh_needed * self.current_price


class SolarPanel:
    """
    Rooftop solar + battery storage.
    High upfront cost, zero marginal cost, weather-dependent.
    Battery allows some storage but limited.
    """
    def __init__(self, params: ModelParameters):
        self.name = "Solar"
        self.params = params
        self.install_cost = params.solar_install_cost
        self.panel_kwh_per_day = params.solar_base_kwh_per_day
        self.battery_capacity = params.solar_battery_capacity
        self.degradation_rate = params.solar_degradation_rate
        self.monthly_maintenance = params.solar_monthly_maintenance

    def size_system_for_demand(self, daily_demand_kwh):
        """
        Calculate the cost and capacity of a solar system sized for the
        household's actual demand. Rich families buy bigger systems.

        Returns (install_cost, panel_kwh, battery_kwh)
        """
        p = self.params
        # Target: cover ~80% of demand (solar can't cover night usage fully)
        target_kwh = daily_demand_kwh * p.solar_target_coverage
        scale_factor = max(target_kwh / self.panel_kwh_per_day, 1.0)

        scaled_cost = self.install_cost * scale_factor
        scaled_panel = self.panel_kwh_per_day * scale_factor
        scaled_battery = self.battery_capacity * scale_factor
        return scaled_cost, scaled_panel, scaled_battery

    def daily_output(self, t, age_years=0, panel_kwh=None):
        """Solar output varies by season and weather."""
        p = self.params
        capacity = panel_kwh if panel_kwh is not None else self.panel_kwh_per_day
        seasonal = p.solar_seasonal_base + p.solar_seasonal_amplitude * np.sin(
            2 * np.pi * (t - p.solar_seasonal_phase) / 365
        )
        weather = np.random.uniform(p.solar_weather_min, p.solar_weather_max)
        degradation = (1 - self.degradation_rate) ** age_years
        return capacity * seasonal * weather * degradation

    def effective_hours(self, t, daily_demand_kwh, age_years=0, panel_kwh=None, battery_kwh=None):
        """How many hours-equivalent of demand can solar cover?"""
        output = self.daily_output(t, age_years, panel_kwh)
        bat = battery_kwh if battery_kwh is not None else self.battery_capacity
        usable = min(output + bat, daily_demand_kwh)
        if daily_demand_kwh > 0:
            return 24 * (usable / daily_demand_kwh)
        return 0

    def get_daily_cost(self, install_cost=None):
        """Amortized daily cost (spread over lifespan)."""
        p = self.params
        cost = install_cost if install_cost is not None else self.install_cost
        return cost / (p.solar_lifespan_years * 365) + self.monthly_maintenance / 30


# ===============================================================================
# HOUSEHOLD AGENT
# ===============================================================================

class Household:
    """
    A household agent with heterogeneous properties.
    Makes energy decisions based on cost, reliability, social influence,
    and personal attributes.
    """

    def __init__(self, agent_id, income_bracket, neighborhood, params: ModelParameters):
        self.id = agent_id
        self.neighborhood = neighborhood
        self.income_bracket = income_bracket
        self.params = params

        # Income and consumption
        income_ranges = params.get_income_ranges()
        low, high = income_ranges[income_bracket]
        self.monthly_income = np.random.uniform(low, high)
        self.daily_demand_kwh = self._compute_demand()
        self.base_demand_kwh = self.daily_demand_kwh

        # Current energy portfolio
        self.has_edl = True
        self.has_generator = True
        self.has_solar = False
        self.solar_age_years = 0
        self.solar_capacity_kwh = 0
        self.solar_battery_kwh = 0
        self.solar_install_cost = 0
        self.savings = self.monthly_income * np.random.uniform(
            params.savings_multiplier_low, params.savings_multiplier_high
        )

        # Self-rationing (lower classes keep generator but barely use it)
        self.is_rationing = False

        # Solar eligibility (renters, apartment-dwellers can't install rooftop solar)
        self.solar_eligible = np.random.random() < params.solar_eligibility_fraction

        # Actual energy consumed (for accurate Gini)
        self.actual_kwh_consumed = 0

        # Behavioral attributes (heterogeneous!)
        self.risk_aversion = np.random.beta(params.risk_aversion_alpha, params.risk_aversion_beta)
        self.environmental_awareness = np.random.beta(params.env_awareness_alpha, params.env_awareness_beta)
        self.social_susceptibility = np.random.beta(params.social_susceptibility_alpha, params.social_susceptibility_beta)
        self.patience = np.random.uniform(params.patience_min, params.patience_max)
        self.trust_in_institutions = np.random.beta(params.trust_alpha, params.trust_beta)

        # Tracking
        self.monthly_energy_cost = 0
        self.energy_burden = 0
        self.satisfaction = 0.5
        self.hours_of_electricity = 0
        self.energy_history = []
        self.cost_history = []
        self.neighbors = []

    def _compute_demand(self):
        """Daily electricity demand correlates with income, with a realistic ceiling."""
        p = self.params
        income_factor = (self.monthly_income / p.demand_income_divisor) * p.demand_income_factor
        raw_demand = p.demand_base_kwh + income_factor + np.random.normal(0, p.demand_noise_std)
        # Even the wealthiest villa caps out around 25 kWh/day
        return min(max(raw_demand, p.demand_base_kwh), p.demand_ceiling_kwh)

    def compute_hours_and_cost(self, edl, generator, solar_spec, t):
        """
        Calculate actual hours of electricity and cost for today.
        Households use EDL first (cheapest), then solar, then generator.
        """
        remaining_demand = self.daily_demand_kwh
        total_cost = 0
        total_hours = 0
        total_kwh_consumed = 0
 
        # 1) EDL (cheapest, but limited hours)
        if self.has_edl:
            edl_fraction = edl.current_hours / 24
            edl_kwh = remaining_demand * edl_fraction
            total_cost += edl.get_cost(edl_kwh)
            total_hours += edl.current_hours
            total_kwh_consumed += edl_kwh
            remaining_demand -= edl_kwh

        # 2) Solar (zero marginal cost if installed)
        if self.has_solar:
            solar_hours = solar_spec.effective_hours(
                t, self.daily_demand_kwh, self.solar_age_years,
                panel_kwh=self.solar_capacity_kwh,
                battery_kwh=self.solar_battery_kwh
            )
            solar_hours = min(solar_hours, 24 - total_hours)
            solar_kwh = remaining_demand * (solar_hours / max(24 - total_hours, 1))
            total_cost += solar_spec.get_daily_cost(self.solar_install_cost)
            total_hours += solar_hours
            total_kwh_consumed += solar_kwh
            remaining_demand -= solar_kwh

        # 3) Generator (fills remaining gap if subscribed)
        if self.has_generator and remaining_demand > 0:
            gen_hours_avail = min(generator.current_hours, 24 - total_hours)
            gen_fraction = gen_hours_avail / max(24 - total_hours, 1)
            gen_kwh = remaining_demand * gen_fraction
            total_cost += generator.get_cost(gen_kwh)
            total_hours += gen_hours_avail
            total_kwh_consumed += gen_kwh
            remaining_demand -= gen_kwh

        # Add flat monthly ishtirak fee (daily portion)
        # In Lebanon, you pay this fee whether you use 1 kWh or 100 kWh
        if self.has_generator:
            total_cost += self.params.gen_fixed_monthly_fee / 30

        self.hours_of_electricity = min(total_hours, 24)
        self.actual_kwh_consumed = total_kwh_consumed
        self.monthly_energy_cost = total_cost * 30
        self.energy_burden = self.monthly_energy_cost / self.monthly_income

        # Satisfaction: if rationing, penalize even if hours look okay
        base_satisfaction = min(self.hours_of_electricity / 24, 1.0)
        if self.is_rationing:
            rationing_penalty = self.daily_demand_kwh / self.base_demand_kwh
            self.satisfaction = base_satisfaction * rationing_penalty
        else:
            self.satisfaction = base_satisfaction

        return total_cost

    def evaluate_solar_adoption(self, edl, generator, solar_spec, t):
        """
        CLASS-BASED solar adoption model.

        Key realistic constraints:
        - Low income: CANNOT adopt solar (no financing, no savings, no credit)
        - Lower-middle: Extremely unlikely (would need years of saving)
        - Middle: Slow adoption (need ~2 years of savings, high friction)
        - Upper-middle: Moderate adoption (can get financing)
        - High: Fast adoption (can pay cash)

        Returns True if household decides to adopt solar this step.
        """
        if self.has_solar:
            return False

        # Structural barrier: renters, apartment-dwellers, no roof access
        if not self.solar_eligible:
            return False

        p = self.params

        # ============================================================
        # CLASS BARRIER: Hard gate based on income bracket
        # ============================================================
        if self.income_bracket == 'low':
            return False

        if self.income_bracket == 'lower_mid':
            if self.savings < solar_spec.install_cost * p.adopt_savings_threshold_lower_mid:
                return False

        # ============================================================
        # Financial Analysis (with DYNAMIC solar sizing)
        # ============================================================
        current_monthly = self.monthly_energy_cost

        # Size the solar system to THIS household's FULL demand
        # (not rationed demand — when you invest in solar, you're buying
        # for your real lifestyle, not for survival mode)
        sized_cost, sized_panel, sized_battery = solar_spec.size_system_for_demand(
            self.base_demand_kwh
        )

        # Projected savings with a properly-sized system
        solar_daily_output = solar_spec.daily_output(t, panel_kwh=sized_panel)
        fraction_covered = min(solar_daily_output / self.base_demand_kwh, p.solar_target_coverage)
        projected_gen_cost = (generator.current_price * self.base_demand_kwh * (1 - fraction_covered) * p.adopt_gen_cost_reduction)
        projected_monthly = (projected_gen_cost + solar_spec.get_daily_cost(sized_cost)) * 30

        monthly_savings = current_monthly - projected_monthly
        if monthly_savings <= 0:
            return False

        payback_years = sized_cost / max(monthly_savings * 12, 1)

        # ============================================================
        # Class-specific affordability and friction
        # ============================================================
        savings_thresholds = p.get_savings_thresholds()
        friction_map = p.get_adoption_friction()

        if self.income_bracket in savings_thresholds:
            can_afford = self.savings >= sized_cost * savings_thresholds[self.income_bracket]
            adoption_friction = friction_map.get(self.income_bracket, 0.005)
        else:
            can_afford = self.savings >= sized_cost * 0.8
            adoption_friction = 0.005

        if not can_afford:
            return False

        payback_acceptable = payback_years <= self.patience * p.adopt_payback_tolerance_multiplier

        financial_score = 0.0
        if payback_acceptable:
            financial_score = np.clip(1.0 - payback_years / p.adopt_financial_max_payback, 0, 1)

        # ============================================================
        # Social Influence (neighbors adopting lowers perceived risk)
        # ============================================================
        if len(self.neighbors) > 0:
            neighbor_solar_frac = sum(1 for n in self.neighbors if n.has_solar) / len(self.neighbors)
        else:
            neighbor_solar_frac = 0

        social_score = 1 / (1 + np.exp(-p.adopt_social_steepness * (neighbor_solar_frac - p.adopt_social_midpoint)))
        social_score *= self.social_susceptibility

        # Dissatisfaction with current situation
        dissatisfaction = 1 - self.satisfaction
        energy_burden_push = np.clip(self.energy_burden - p.adopt_burden_threshold, 0, 1) * p.adopt_burden_scale

        # Environmental motivation
        env_score = self.environmental_awareness * p.adopt_env_scale

        # Trust barrier
        trust_barrier = (1 - self.trust_in_institutions) * p.adopt_trust_scale

        # ============================================================
        # Combined Decision
        # ============================================================
        adoption_utility = (
            p.adopt_weight_financial * financial_score +
            p.adopt_weight_social * social_score +
            p.adopt_weight_dissatisfaction * dissatisfaction +
            p.adopt_weight_burden * energy_burden_push +
            p.adopt_weight_environmental * env_score
            - trust_barrier * self.risk_aversion
        )

        # Probabilistic adoption scaled by class friction
        adoption_probability = 1 / (1 + np.exp(-p.adopt_decision_steepness * (adoption_utility - p.adopt_decision_midpoint)))
        return np.random.random() < adoption_probability * adoption_friction

    def evaluate_generator_dropout(self, generator):
        """
        Generator dropout with CLASS-SPECIFIC behavior.

        Four distinct responses to unaffordable generator costs:

        1. EXTREME RATIONING (low income): At pain threshold, they slash
           consumption to survival-level. They keep the ishtirak because
           it's communal. They ONLY fully drop out when the subscription
           eats more than extreme_burden of their income even at max rationing.

        2. SELF-RATIONING (lower-middle): At pain threshold, they downgrade
           to minimum amperage and only run the fridge and a lightbulb.

        3. MIDDLE CLASS SQUEEZE: They hold on much longer because they NEED
           electricity. This makes them the primary victims of the death spiral.

        4. VOLUNTARY DROPOUT (solar adopters): If the household has solar
           and the generator is redundant, they cancel the subscription.
        """
        if not self.has_generator:
            return False

        p = self.params

        # Use the EXACT same energy burden that is plotted on the chart for rationing decisions.
        perceived_burden = self.energy_burden
        
        # We keep the hypothetical worst-case cost specifically for solar adopters to judge 
        # if the cartel has become "too greedy" to stay subscribed to.
        hypothetical_gen_ratio = (generator.current_price * self.daily_demand_kwh * 30 + p.gen_fixed_monthly_fee) / self.monthly_income

        # ============================================================
        # LOW INCOME: EXTREME RATIONING at pain threshold
        # ============================================================
        if perceived_burden > p.dropout_pain_threshold and not self.has_solar:
            if self.income_bracket == 'low':
                if not self.is_rationing:
                    self.is_rationing = True
                    self.daily_demand_kwh = self.base_demand_kwh * p.rationing_level_low
                    return False
                # Already rationing — check if even that is unaffordable
                rationed_cost = generator.current_price * self.daily_demand_kwh * 30
                rationed_ratio = rationed_cost / self.monthly_income
                if rationed_ratio > p.dropout_extreme_burden:
                    return np.random.random() < p.dropout_extreme_probability

        # ============================================================
        # LOWER-MIDDLE: SELF-RATIONING (NOT dropout)
        # ============================================================
        if perceived_burden > p.dropout_pain_threshold and not self.has_solar:
            if self.income_bracket == 'lower_mid' and not self.is_rationing:
                self.is_rationing = True
                self.daily_demand_kwh = self.base_demand_kwh * p.rationing_level_lower_mid
                return False

        # ============================================================
        # MIDDLE CLASS: SELF-RATIONING then HOLD ON
        # At 30% burden, they don't quit — they downgrade from 10A to 5A.
        # Fridge, WiFi router, a fan. No more AC, no more water heater.
        # This mirrors the real "amp downgrade" behavior in Lebanon.
        # They only fully disconnect if rationed cost STILL exceeds 50%.
        # ============================================================
        if perceived_burden > p.dropout_middle_threshold and not self.has_solar:
            if self.income_bracket == 'middle':
                if not self.is_rationing:
                    self.is_rationing = True
                    self.daily_demand_kwh = self.base_demand_kwh * p.rationing_level_middle
                    return False  # KEEP the subscription, just downgrade amps
                # Already rationing — check if even that is unaffordable
                rationed_cost = generator.current_price * self.daily_demand_kwh * 30
                rationed_ratio = rationed_cost / self.monthly_income
                if rationed_ratio > p.dropout_extreme_burden:
                    return np.random.random() < p.dropout_middle_probability

        # ============================================================
        # VOLUNTARY DROPOUT: Solar adopters leaving the cartel
        # ============================================================
        if self.has_solar:
            if hypothetical_gen_ratio > p.dropout_solar_burden_threshold and self.satisfaction > p.dropout_solar_satisfaction_threshold:
                return np.random.random() < p.dropout_solar_probability

        return False

    def step_savings(self, daily_cost):
        """Update savings after daily energy expenditure."""
        p = self.params
        daily_income = self.monthly_income / 30
        self.savings += daily_income - daily_cost - (daily_income * p.other_expenses_fraction)
        self.savings = max(self.savings, 0)


# ===============================================================================
# MODEL
# ===============================================================================

class LebanonElectricityModel:
    """
    The main ABM model. Orchestrates agents, energy sources, and data collection.
    """

    def __init__(self, params: ModelParameters = None):
        """
        Parameters
        ----------
        params : ModelParameters
            Centralized configuration. If None, uses defaults.
        """
        if params is None:
            params = ModelParameters()
        self.params = params

        self.INCOME_DISTRIBUTION = params.get_income_distribution()
        self.n_households = params.n_households
        self.n_neighborhoods = params.n_neighborhoods
        self.n_days = params.n_days
        self.t = 0

        # Initialize energy sources
        self.edl = EDL(params)
        self.generator = PrivateGenerator(params)
        self.solar_spec = SolarPanel(params)

        # Create households with realistic income distribution
        self.households = []
        for i in range(self.n_households):
            bracket = np.random.choice(
                list(self.INCOME_DISTRIBUTION.keys()),
                p=list(self.INCOME_DISTRIBUTION.values())
            )
            neighborhood = np.random.randint(0, self.n_neighborhoods)
            h = Household(i, bracket, neighborhood, params)
            self.households.append(h)

        # Build social network
        self._build_network(params.network_type)

        # Initial solar adopters (early adopters - small fraction of high income)
        for h in self.households:
            if h.income_bracket == 'high' and np.random.random() < params.initial_solar_fraction_high:
                sized_cost, sized_panel, sized_battery = self.solar_spec.size_system_for_demand(
                    h.daily_demand_kwh
                )
                h.has_solar = True
                h.solar_capacity_kwh = sized_panel
                h.solar_battery_kwh = sized_battery
                h.solar_install_cost = sized_cost
                h.savings -= sized_cost

        # -- Data Collection --
        self.data = {
            'day': [],
            'edl_hours': [],
            'gen_price': [],
            'gen_demand_ratio': [],
            'solar_adoption_rate': [],
            'solar_adoption_by_income': {b: [] for b in self.INCOME_DISTRIBUTION},
            'gen_subscription_by_income': {b: [] for b in self.INCOME_DISTRIBUTION},
            'mean_energy_burden': [],
            'mean_energy_burden_by_income': {b: [] for b in self.INCOME_DISTRIBUTION},
            'mean_satisfaction': [],
            'mean_satisfaction_by_income': {b: [] for b in self.INCOME_DISTRIBUTION},
            'gini_energy_access': [],
            'energy_poverty_rate': [],
            'total_solar_adopters': [],
            'new_adoptions_daily': [],
        }

    def _build_network(self, network_type):
        """
        Build social network connecting households.
        Uses a small-world network for realistic social dynamics:
        - Mostly connected to neighbors (same neighborhood)
        - Some long-range connections (family, work)
        """
        p = self.params
        neighborhoods = defaultdict(list)
        for h in self.households:
            neighborhoods[h.neighborhood].append(h)

        if network_type == 'small_world':
            for nhood_members in neighborhoods.values():
                n = len(nhood_members)
                k = min(p.network_neighbors_k, n - 1)
                for i, h in enumerate(nhood_members):
                    for j in range(1, k // 2 + 1):
                        neighbor = nhood_members[(i + j) % n]
                        if neighbor not in h.neighbors:
                            h.neighbors.append(neighbor)
                            neighbor.neighbors.append(h)

            for h in self.households:
                for i, neighbor in enumerate(list(h.neighbors)):
                    if np.random.random() < p.network_rewire_probability:
                        new_neighbor = np.random.choice(self.households)
                        if new_neighbor != h and new_neighbor not in h.neighbors:
                            h.neighbors[i] = new_neighbor
                            new_neighbor.neighbors.append(h)

        elif network_type == 'clustered':
            for nhood_members in neighborhoods.values():
                for h in nhood_members:
                    n_connections = min(p.network_clustered_connections, len(nhood_members) - 1)
                    candidates = [x for x in nhood_members if x != h]
                    selected = np.random.choice(candidates, size=min(n_connections, len(candidates)), replace=False)
                    for s in selected:
                        if s not in h.neighbors:
                            h.neighbors.append(s)
                            s.neighbors.append(h)

        else:  # random
            for h in self.households:
                n_connections = np.random.randint(p.network_random_min, p.network_random_max)
                candidates = [x for x in self.households if x != h]
                selected = np.random.choice(candidates, size=n_connections, replace=False)
                for s in selected:
                    if s not in h.neighbors:
                        h.neighbors.append(s)
                        s.neighbors.append(h)

    def step(self):
        """Advance the simulation by one day."""
        t = self.t
        p = self.params

        # 1) Update energy sources
        self.edl.step(t)

        # VOLUME-BASED Death Spiral (not headcount!)
        total_gen_demand = sum(
            h.daily_demand_kwh for h in self.households if h.has_generator
        )
        baseline_demand = sum(h.base_demand_kwh for h in self.households)
        demand_ratio = total_gen_demand / max(baseline_demand, 1)
        self.generator.step(t, demand_ratio)

        # 2) Household decisions
        new_adoptions = 0
        for h in self.households:
            daily_cost = h.compute_hours_and_cost(
                self.edl, self.generator, self.solar_spec, t
            )
            h.step_savings(daily_cost)

            # Solar adoption decision (monthly)
            if t % p.solar_decision_interval == 0:
                if h.evaluate_solar_adoption(self.edl, self.generator, self.solar_spec, t):
                    # Size to FULL demand — they're investing for their real lifestyle
                    sized_cost, sized_panel, sized_battery = self.solar_spec.size_system_for_demand(
                        h.base_demand_kwh
                    )
                    h.has_solar = True
                    h.solar_age_years = 0
                    h.solar_capacity_kwh = sized_panel
                    h.solar_battery_kwh = sized_battery
                    h.solar_install_cost = sized_cost
                    h.savings -= sized_cost * p.solar_down_payment
                    new_adoptions += 1

                    # RESTORE full demand — they escaped the rationing trap
                    if h.is_rationing:
                        h.daily_demand_kwh = h.base_demand_kwh
                        h.is_rationing = False

            # Generator dropout decision (daily — survival decisions)
            if h.evaluate_generator_dropout(self.generator):
                h.has_generator = False

            # Age solar panels
            if h.has_solar:
                h.solar_age_years += 1 / 365

        # 3) Collect data
        self._collect_data(new_adoptions)
        self.t += 1

    def _collect_data(self, new_adoptions):
        """Record daily metrics."""
        p = self.params
        self.data['day'].append(self.t)
        self.data['edl_hours'].append(self.edl.current_hours)
        self.data['gen_price'].append(self.generator.current_price)

        gen_subs = sum(1 for h in self.households if h.has_generator)
        self.data['gen_demand_ratio'].append(gen_subs / self.n_households)

        solar_count = sum(1 for h in self.households if h.has_solar)
        self.data['solar_adoption_rate'].append(solar_count / self.n_households)
        self.data['total_solar_adopters'].append(solar_count)
        self.data['new_adoptions_daily'].append(new_adoptions)

        # By income bracket
        for bracket in self.INCOME_DISTRIBUTION:
            bracket_hh = [h for h in self.households if h.income_bracket == bracket]
            if bracket_hh:
                solar_frac = sum(1 for h in bracket_hh if h.has_solar) / len(bracket_hh)
                self.data['solar_adoption_by_income'][bracket].append(solar_frac)

                gen_frac = sum(1 for h in bracket_hh if h.has_generator) / len(bracket_hh)
                self.data['gen_subscription_by_income'][bracket].append(gen_frac)

                mean_burden = np.mean([h.energy_burden for h in bracket_hh])
                self.data['mean_energy_burden_by_income'][bracket].append(mean_burden)

                mean_sat = np.mean([h.satisfaction for h in bracket_hh])
                self.data['mean_satisfaction_by_income'][bracket].append(mean_sat)

        # Aggregate metrics
        burdens = [h.energy_burden for h in self.households]
        self.data['mean_energy_burden'].append(np.mean(burdens))
        self.data['energy_poverty_rate'].append(
            sum(1 for b in burdens if b > p.energy_poverty_threshold) / self.n_households
        )
        self.data['mean_satisfaction'].append(
            np.mean([h.satisfaction for h in self.households])
        )

        # Gini coefficient of ACTUAL kWh consumed (not hours of connection)
        kwh = sorted([h.actual_kwh_consumed for h in self.households])
        n = len(kwh)
        cumulative = np.cumsum(kwh)
        gini = (2 * np.sum((np.arange(1, n+1) * kwh)) - (n + 1) * cumulative[-1]) / (n * cumulative[-1]) if cumulative[-1] > 0 else 0
        self.data['gini_energy_access'].append(gini)

    def run(self, verbose=True):
        """Run the full simulation."""
        if verbose:
            print(f"{'='*60}")
            print(f"  Lebanon Electricity ABM - {self.n_households} households, {self.n_days} days")
            print(f"  EDL: {self.edl.base_hours}h/day | Generator: ${self.generator.base_price}/kWh")
            print(f"  Solar cost: ${self.solar_spec.install_cost}")
            print(f"{'='*60}")

        for day in range(self.n_days):
            self.step()

            if verbose and (day + 1) % 90 == 0:
                solar_pct = self.data['solar_adoption_rate'][-1] * 100
                burden = self.data['mean_energy_burden'][-1] * 100
                gen_price = self.data['gen_price'][-1]
                poverty = self.data['energy_poverty_rate'][-1] * 100
                print(f"  Day {day+1:4d} | Solar: {solar_pct:5.1f}% | "
                      f"Gen Price: ${gen_price:.3f}/kWh | "
                      f"Energy Burden: {burden:4.1f}% | "
                      f"Energy Poverty: {poverty:4.1f}%")

        if verbose:
            print(f"\n{'='*60}")
            print(f"  SIMULATION COMPLETE")
            final_solar = self.data['solar_adoption_rate'][-1] * 100
            print(f"  Final solar adoption: {final_solar:.1f}%")
            print(f"{'='*60}\n")

    def plot_results(self, save_path=None):
        """Generate comprehensive visualization of simulation results."""
        import warnings
        warnings.filterwarnings('ignore', message='.*tight_layout.*')
        fig = plt.figure(figsize=(15, 10), constrained_layout=False)
        fig.suptitle("Lebanon Electricity Crisis - Agent-Based Model Results",
                     fontsize=16, fontweight='bold')
        gs = gridspec.GridSpec(3, 2, hspace=0.5, wspace=0.35)

        days = np.array(self.data['day'])
        months = days / 30

        colors = {
            'low': '#e74c3c',
            'lower_mid': '#e67e22',
            'middle': '#f1c40f',
            'upper_mid': '#2ecc71',
            'high': '#3498db'
        }
        labels = {
            'low': 'Low Income',
            'lower_mid': 'Lower-Middle',
            'middle': 'Middle',
            'upper_mid': 'Upper-Middle',
            'high': 'High Income'
        }

        # -- 1. Solar Adoption by Income Bracket --
        ax1 = fig.add_subplot(gs[0, 0])
        for bracket in self.INCOME_DISTRIBUTION:
            data = np.array(self.data['solar_adoption_by_income'][bracket]) * 100
            ax1.plot(months, data, color=colors[bracket], label=labels[bracket], linewidth=1.5)
        ax1.set_xlabel("Month")
        ax1.set_ylabel("Solar Adoption (%)")
        ax1.set_title("Solar Adoption by Income Bracket")
        ax1.legend(fontsize=8, loc='upper left')
        ax1.grid(True, alpha=0.3)

        # -- 2. Generator Price & Demand --
        ax2 = fig.add_subplot(gs[0, 1])
        ax2_twin = ax2.twinx()
        gen_prices_smooth = np.convolve(self.data['gen_price'], np.ones(30)/30, mode='valid')
        gen_demand_smooth = np.convolve(self.data['gen_demand_ratio'], np.ones(30)/30, mode='valid')
        m_smooth = months[:len(gen_prices_smooth)]
        ax2.plot(m_smooth, gen_prices_smooth, color='#e74c3c', linewidth=1.5, label='Gen Price ($/kWh)')
        ax2_twin.plot(m_smooth, np.array(gen_demand_smooth)*100, color='#3498db',
                      linewidth=1.5, linestyle='--', label='Gen Subscribers (%)')
        ax2.set_xlabel("Month")
        ax2.set_ylabel("Price ($/kWh)", color='#e74c3c')
        ax2_twin.set_ylabel("Subscribers (%)", color='#3498db')
        ax2.set_title("Generator Cartel: Price vs Demand Feedback")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper right')
        ax2.grid(True, alpha=0.3)

        # -- 3. Energy Burden by Income --
        ax3 = fig.add_subplot(gs[1, 0])
        for bracket in self.INCOME_DISTRIBUTION:
            data = np.array(self.data['mean_energy_burden_by_income'][bracket]) * 100
            if len(data) > 30:
                data = np.convolve(data, np.ones(30)/30, mode='valid')
                m = months[:len(data)]
            else:
                m = months
            ax3.plot(m, data, color=colors[bracket], label=labels[bracket], linewidth=1.5)
        ax3.axhline(y=10, color='red', linestyle=':', alpha=0.5, label='Energy Poverty Line (10%)')
        ax3.set_xlabel("Month")
        ax3.set_ylabel("Energy Burden (% of income)")
        ax3.set_title("Energy Burden by Income Bracket")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # -- 4. Energy Inequality (Gini) & Poverty Rate --
        ax4 = fig.add_subplot(gs[1, 1])
        gini_smooth = np.convolve(self.data['gini_energy_access'], np.ones(30)/30, mode='valid')
        poverty_smooth = np.convolve(self.data['energy_poverty_rate'], np.ones(30)/30, mode='valid')
        m_g = months[:len(gini_smooth)]
        m_p = months[:len(poverty_smooth)]
        ax4.plot(m_g, gini_smooth, color='#8e44ad', linewidth=1.5, label='Gini (Energy Access)')
        ax4_twin = ax4.twinx()
        ax4_twin.plot(m_p, np.array(poverty_smooth)*100, color='#e74c3c',
                      linewidth=1.5, linestyle='--', label='Energy Poverty Rate (%)')
        ax4.set_xlabel("Month")
        ax4.set_ylabel("Gini Coefficient", color='#8e44ad')
        ax4_twin.set_ylabel("Poverty Rate (%)", color='#e74c3c')
        ax4.set_title("Energy Inequality & Poverty")
        lines1, labels1 = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
        ax4.grid(True, alpha=0.3)

        # -- 5. Generator Subscription by Income (THE DEATH SPIRAL) --
        ax5 = fig.add_subplot(gs[2, 0])
        for bracket in self.INCOME_DISTRIBUTION:
            data = np.array(self.data['gen_subscription_by_income'][bracket]) * 100
            if len(data) > 30:
                data = np.convolve(data, np.ones(30)/30, mode='valid')
                m = months[:len(data)]
            else:
                m = months
            ax5.plot(m, data, color=colors[bracket], label=labels[bracket], linewidth=1.5)
        ax5.set_xlabel("Month")
        ax5.set_ylabel("Generator Subscribers (%)")
        ax5.set_title("Generator Subscription by Income (Death Spiral)")
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)

        # -- 6. Satisfaction by Income --
        ax6 = fig.add_subplot(gs[2, 1])
        for bracket in self.INCOME_DISTRIBUTION:
            data = np.array(self.data['mean_satisfaction_by_income'][bracket]) * 100
            if len(data) > 30:
                data = np.convolve(data, np.ones(30)/30, mode='valid')
                m = months[:len(data)]
            else:
                m = months
            ax6.plot(m, data, color=colors[bracket], label=labels[bracket], linewidth=1.5)
        ax6.set_xlabel("Month")
        ax6.set_ylabel("Satisfaction (%)")
        ax6.set_title("Energy Satisfaction by Income Bracket")
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)

        fig.subplots_adjust(left=0.06, right=0.94, top=0.93, bottom=0.06, hspace=0.5, wspace=0.35)
        plt.show()

    def summary_statistics(self):
        """Print summary statistics for the simulation."""
        print("\n" + "="*60)
        print("  SUMMARY STATISTICS")
        print("="*60)

        for bracket in self.INCOME_DISTRIBUTION:
            bracket_hh = [h for h in self.households if h.income_bracket == bracket]
            n = len(bracket_hh)
            solar_pct = sum(1 for h in bracket_hh if h.has_solar) / n * 100
            gen_pct = sum(1 for h in bracket_hh if h.has_generator) / n * 100
            avg_burden = np.mean([h.energy_burden for h in bracket_hh]) * 100
            avg_hours = np.mean([h.hours_of_electricity for h in bracket_hh])
            avg_sat = np.mean([h.satisfaction for h in bracket_hh]) * 100

            print(f"\n  {bracket.upper()} (n={n}):")
            print(f"    Solar adoption:   {solar_pct:5.1f}%")
            print(f"    Generator sub:    {gen_pct:5.1f}%")
            print(f"    Energy burden:    {avg_burden:5.1f}% of income")
            print(f"    Daily hours:      {avg_hours:5.1f} hrs")
            print(f"    Satisfaction:     {avg_sat:5.1f}%")

        # Identify the "middle-income trap"
        print(f"\n  {'-'*50}")
        print(f"  KEY FINDING - MIDDLE-INCOME VULNERABILITY:")
        mid_hh = [h for h in self.households if h.income_bracket in ('lower_mid', 'middle')]
        low_hh = [h for h in self.households if h.income_bracket == 'low']
        high_hh = [h for h in self.households if h.income_bracket in ('upper_mid', 'high')]

        if mid_hh and low_hh and high_hh:
            mid_burden = np.mean([h.energy_burden for h in mid_hh]) * 100
            low_burden = np.mean([h.energy_burden for h in low_hh]) * 100
            high_burden = np.mean([h.energy_burden for h in high_hh]) * 100
            mid_solar = sum(1 for h in mid_hh if h.has_solar) / len(mid_hh) * 100

            print(f"    Low-income burden:    {low_burden:.1f}%")
            print(f"    Middle-income burden: {mid_burden:.1f}%")
            print(f"    High-income burden:   {high_burden:.1f}%")
            print(f"    Middle-income solar:  {mid_solar:.1f}%")
            print(f"    -> Middle income carries disproportionate burden relative")
            print(f"      to their ability to transition to solar.")

        print(f"\n  {'-'*50}")
        print(f"  ENERGY JUSTICE METRICS:")
        final_gini = self.data['gini_energy_access'][-1]
        final_poverty = self.data['energy_poverty_rate'][-1] * 100
        print(f"    Gini (energy access): {final_gini:.3f}")
        print(f"    Energy poverty rate:  {final_poverty:.1f}%")
        print("="*60)


    @classmethod
    def run_sensitivity_analysis(cls):
        """
        One-At-a-Time (OAT) Sensitivity Analysis.

        Tests 5 key parameters across low/baseline/high values while holding
        all others at default. Produces 3 tornado charts (one per output metric)
        on a separate figure.
        """
        import warnings
        warnings.filterwarnings('ignore', message='.*tight_layout.*')

        # Define the 5 parameters to test
        oat_params = {
            'gen_captive_markup_slope': {
                'label': 'Cartel Greed\n(markup slope)',
                'low': 0.7, 'baseline': 1.0, 'high': 1.3
            },
            'solar_eligibility_fraction': {
                'label': 'Solar Eligibility\n(% of households)',
                'low': 0.25, 'baseline': 0.35, 'high': 0.45
            },
            'gen_overcharge_multiplier': {
                'label': 'Enforcement Gap\n(overcharge multiplier)',
                'low': 1.30, 'baseline': 1.70, 'high': 2.00
            },
            'solar_install_cost': {
                'label': 'Solar Install Cost\n(USD)',
                'low': 2000.0, 'baseline': 3000.0, 'high': 4500.0
            },
            'adopt_friction_middle': {
                'label': 'Middle-Class\nAdoption Speed',
                'low': 0.04, 'baseline': 0.08, 'high': 0.15
            },
        }

        # Output metrics to measure
        output_metrics = {
            'energy_poverty': {'label': 'Energy Poverty Rate (%)', 'color_low': '#2ecc71', 'color_high': '#e74c3c'},
            'solar_adoption': {'label': 'Solar Adoption Rate (%)', 'color_low': '#2ecc71', 'color_high': '#e74c3c'},
            'gen_price_peak': {'label': 'Generator Peak Price ($/kWh)', 'color_low': '#2ecc71', 'color_high': '#e74c3c'},
        }

        # --- Configuration ---
        N_RUNS = 5                # Runs per setting (averaged for stability)
        SEEDS = [1, 2, 3, 4, 5]  # Fixed seeds for reproducibility
        WINDOW = 90              # Days to average for energy poverty (last 3 months)

        def extract_metrics(model):
            """Extract output metrics from a completed model run."""
            ep_series = [x * 100 for x in model.data['energy_poverty_rate']]
            return {
                'energy_poverty': np.mean(ep_series[-WINDOW:]),
                'solar_adoption': sum(1 for h in model.households if h.has_solar) / len(model.households) * 100,
                'gen_price_peak': max(model.data['gen_price']),
            }

        def run_averaged(label, extra_kwargs=None):
            """Run N_RUNS simulations with fixed seeds and return averaged metrics."""
            all_metrics = []
            for seed in SEEDS:
                np.random.seed(seed)
                kwargs = {'n_days': 365 * 6, 'n_households': 500}
                if extra_kwargs:
                    kwargs.update(extra_kwargs)
                params = ModelParameters(**kwargs)
                model = LebanonElectricityModel(params=params)
                model.run(verbose=False)
                all_metrics.append(extract_metrics(model))
            # Average across all runs
            return {key: np.mean([m[key] for m in all_metrics]) for key in all_metrics[0]}

        # Run baseline (averaged over N_RUNS)
        print("\n" + "=" * 60)
        print(f"  SENSITIVITY ANALYSIS (OAT) — {N_RUNS} runs per setting")
        print("=" * 60)
        print(f"\n  Running BASELINE ({N_RUNS} runs)...")
        baseline_results = run_averaged("Baseline")

        print(f"  Baseline: Poverty={baseline_results['energy_poverty']:.1f}%, "
              f"Solar={baseline_results['solar_adoption']:.1f}%, "
              f"Peak Price=${baseline_results['gen_price_peak']:.3f}")

        # Run OAT: vary each parameter at low and high (averaged)
        results = {}
        for param_name, param_config in oat_params.items():
            results[param_name] = {}
            for level in ['low', 'high']:
                value = param_config[level]
                print(f"  Running {param_name} = {value} ({level}, {N_RUNS} runs)...")
                results[param_name][level] = run_averaged(
                    f"{param_name}={value}",
                    extra_kwargs={param_name: value}
                )

        # Print results table
        print(f"\n  {'Parameter':<30s} {'Low':>10s} {'Baseline':>10s} {'High':>10s}")
        print(f"  {'-'*60}")
        for metric_key, metric_info in output_metrics.items():
            print(f"\n  {metric_info['label']}:")
            for param_name, param_config in oat_params.items():
                low_val = results[param_name]['low'][metric_key]
                base_val = baseline_results[metric_key]
                high_val = results[param_name]['high'][metric_key]
                print(f"    {param_config['label'].replace(chr(10), ' '):<28s} {low_val:>10.1f} {base_val:>10.1f} {high_val:>10.1f}")

        # ===== PLOT TORNADO CHARTS =====
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=False)
        fig.suptitle("Sensitivity Analysis — Tornado Charts (OAT)",
                     fontsize=16, fontweight='bold')

        param_labels = [oat_params[p]['label'] for p in oat_params]

        for idx, (metric_key, metric_info) in enumerate(output_metrics.items()):
            ax = axes[idx]
            base_val = baseline_results[metric_key]

            low_deltas = []
            high_deltas = []
            for param_name in oat_params:
                low_deltas.append(results[param_name]['low'][metric_key] - base_val)
                high_deltas.append(results[param_name]['high'][metric_key] - base_val)

            # Sort by total bar width (widest at top)
            widths = [abs(h - l) for l, h in zip(low_deltas, high_deltas)]
            sorted_indices = sorted(range(len(widths)), key=lambda i: widths[i])

            sorted_labels = [param_labels[i] for i in sorted_indices]
            sorted_low = [low_deltas[i] for i in sorted_indices]
            sorted_high = [high_deltas[i] for i in sorted_indices]

            y_pos = np.arange(len(sorted_labels))

            for i in range(len(sorted_labels)):
                # Low-value bar (extending left or right from baseline)
                ax.barh(y_pos[i], sorted_low[i], height=0.6, left=0,
                        color=metric_info['color_low'], alpha=0.75, edgecolor='white')
                # High-value bar
                ax.barh(y_pos[i], sorted_high[i], height=0.6, left=0,
                        color=metric_info['color_high'], alpha=0.75, edgecolor='white')

            ax.axvline(x=0, color='black', linewidth=1.2)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sorted_labels, fontsize=9)
            ax.set_xlabel(f"Change from Baseline ({base_val:.1f})")
            ax.set_title(metric_info['label'], fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')

            # Add legend only on first chart
            if idx == 0:
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor=metric_info['color_low'], alpha=0.75, label='Parameter at Low Bound'),
                    Patch(facecolor=metric_info['color_high'], alpha=0.75, label='Parameter at High Bound'),
                ]
                ax.legend(handles=legend_elements, fontsize=8, loc='lower right')

        fig.subplots_adjust(left=0.22, right=0.95, top=0.92, bottom=0.06, hspace=0.45)
        plt.show()

        return baseline_results, results


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  LEBANON ELECTRICITY CRISIS -- AGENT-BASED MODEL")
    print("  Applied Mathematics Research Project")
    print("=" * 60)

    # -- Create parameters (all defaults — modify here for calibration) --
    params = ModelParameters()

    # -- Run baseline simulation --
    model = LebanonElectricityModel(params=params)

    model.run(verbose=True)
    model.summary_statistics()
    model.plot_results(save_path=None)

    # -- Run OAT Sensitivity Analysis (separate figure) --
    LebanonElectricityModel.run_sensitivity_analysis()