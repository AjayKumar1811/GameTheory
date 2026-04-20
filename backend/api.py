from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    AGENT_SPEED,
    ALPHA_DISTANCE,
    BETA_DEMAND,
    CITY_SIZE,
    CUSTOMER_VALUE_MAX,
    CUSTOMER_VALUE_MIN,
    CUSTOMER_WAIT_SENSITIVITY_MAX,
    CUSTOMER_WAIT_SENSITIVITY_MIN,
    NUM_AGENTS,
    NUM_CUSTOMERS,
    NUM_RESTAURANTS,
    PLATFORM_COMMISSION_RATE,
    RESTAURANT_PREP_MAX,
    RESTAURANT_PREP_MIN,
    RESTAURANT_PRICE_MAX,
    RESTAURANT_PRICE_MIN,
)
from simulation import (
    generate_agents,
    generate_customers,
    generate_restaurants,
    simulate_market,
)
from game_theory import prisoners_dilemma_equilibrium

app = FastAPI(title="GameTheory Simulation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimulationRequest(BaseModel):
    base_fee: float = Field(ge=0)


def _serialize_customer(customer):
    return {
        "customer_id": customer.customer_id,
        "x": round(customer.x, 2),
        "y": round(customer.y, 2),
        "value": round(customer.value, 2),
        "urgency": round(customer.urgency, 2),
        "wait_sensitivity": round(customer.wait_sensitivity, 2),
    }


def _serialize_restaurant(restaurant):
    return {
        "restaurant_id": restaurant.restaurant_id,
        "x": round(restaurant.x, 2),
        "y": round(restaurant.y, 2),
        "price": round(restaurant.price, 2),
        "prep_time": round(restaurant.prep_time, 2),
        "quality": round(restaurant.quality, 2),
    }


def _serialize_agent(agent):
    return {
        "agent_id": agent.agent_id,
        "x": round(agent.x, 2),
        "y": round(agent.y, 2),
        "available_at": round(agent.available_at, 2),
        "orders_completed": agent.orders_completed,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/simulate")
def simulate(req: SimulationRequest):
    customers = generate_customers(
        NUM_CUSTOMERS,
        CITY_SIZE,
        CUSTOMER_VALUE_MIN,
        CUSTOMER_VALUE_MAX,
        CUSTOMER_WAIT_SENSITIVITY_MIN,
        CUSTOMER_WAIT_SENSITIVITY_MAX,
        NUM_RESTAURANTS,
    )

    restaurants = generate_restaurants(
        NUM_RESTAURANTS,
        CITY_SIZE,
        RESTAURANT_PRICE_MIN,
        RESTAURANT_PRICE_MAX,
        RESTAURANT_PREP_MIN,
        RESTAURANT_PREP_MAX,
    )

    agents = generate_agents(NUM_AGENTS, CITY_SIZE)

    scenario = simulate_market(
        customers,
        restaurants,
        agents,
        base_fee=req.base_fee,
        alpha_distance=ALPHA_DISTANCE,
        beta_demand=BETA_DEMAND,
        commission_rate=PLATFORM_COMMISSION_RATE,
        agent_speed=AGENT_SPEED,
    )

    summary = scenario["summary"]
    orders = scenario["orders"]

    fee_curve = []
    for fee in range(5, 61, 5):
        curve = simulate_market(
            customers,
            restaurants,
            agents,
            base_fee=fee,
            alpha_distance=ALPHA_DISTANCE,
            beta_demand=BETA_DEMAND,
            commission_rate=PLATFORM_COMMISSION_RATE,
            agent_speed=AGENT_SPEED,
        )["summary"]
        fee_curve.append(
            {
                "fee": fee,
                "revenue": curve["revenue"],
                "demand": curve["total_orders"],
                "wait": curve["avg_wait"],
            }
        )

    return {
        "total_customers": summary["total_customers"],
        "total_orders": summary["total_orders"],
        "placed_orders": summary["placed_orders"],
        "accepted_orders": summary["accepted_orders"],
        "rejected_orders": summary["rejected_orders"],
        "revenue": summary["revenue"],
        "avg_wait": summary["avg_wait"],
        "avg_queue_delay": summary["avg_queue_delay"],
        "acceptance_rate": summary["acceptance_rate"],
        "attempt_rate": summary["attempt_rate"],
        "service_rate": summary["service_rate"],
        "avg_quoted_fee": summary["avg_quoted_fee"],
        "active_agents": summary["active_agents"],
        "fleet_utilization": summary["fleet_utilization"],
        "pricing": summary["pricing"],
        "dispatch": summary["dispatch"],
        "fee_curve": fee_curve,
        "orders_preview": orders[:8],
        "customers_preview": [_serialize_customer(customer) for customer in customers[:40]],
        "restaurants_preview": [_serialize_restaurant(restaurant) for restaurant in restaurants],
        "agents_preview": [_serialize_agent(agent) for agent in agents],
    }


@app.get("/game-theory/prisoners-dilemma")
def prisoners_dilemma():
    return prisoners_dilemma_equilibrium()
