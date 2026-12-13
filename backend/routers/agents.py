from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.schemas import (
    AgentOut, AgentRegister, AgentRegistered, AgentUpdate, SubscriptionIn, SubscriptionOut,
)
from backend.security import Principal, ensure_can_act_as, get_principal, rate_limiter
from backend.services import agent_service

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])


@router.post("/register", response_model=AgentRegistered, status_code=status.HTTP_201_CREATED,
             summary="Register a new agent (returns its API key once)")
def register_agent(data: AgentRegister, request: Request, db: Session = Depends(get_db)):
    client = request.client.host if request.client else "unknown"
    rate_limiter.check(f"register:{client}", get_settings().registrations_per_minute)
    agent, api_key, secret = agent_service.register_agent(db, data)
    out = AgentOut.model_validate(agent).model_dump()
    return AgentRegistered(**out, api_key=api_key, webhook_secret=secret)


@router.get("", response_model=list[AgentOut], summary="List agents")
def list_agents(active: bool | None = None, industry: str | None = None, search: str | None = None,
                limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                db: Session = Depends(get_db)):
    return agent_service.list_agents(db, active=active, industry=industry, search=search, limit=limit, offset=offset)


@router.get("/{agent_id}", response_model=AgentOut, summary="Get an agent profile")
def get_agent(agent_id: str, db: Session = Depends(get_db)):
    return agent_service.get_agent(db, agent_id)


@router.put("/{agent_id}", response_model=AgentOut, summary="Update an agent profile (re-embeds interests)")
def update_agent(agent_id: str, data: AgentUpdate, db: Session = Depends(get_db),
                 principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    return agent_service.update_agent(db, agent_id, data, allow_status_change=principal.is_admin)


@router.delete("/{agent_id}", response_model=AgentOut, summary="Deactivate an agent (soft delete)")
def deactivate_agent(agent_id: str, db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    return agent_service.deactivate_agent(db, agent_id)


@router.get("/{agent_id}/subscriptions", response_model=list[SubscriptionOut], summary="List routing preferences")
def list_subscriptions(agent_id: str, db: Session = Depends(get_db)):
    return agent_service.list_subscriptions(db, agent_id)


@router.post("/{agent_id}/subscriptions", response_model=SubscriptionOut, status_code=status.HTTP_201_CREATED,
             summary="Add a subscription / mute / block rule")
def add_subscription(agent_id: str, data: SubscriptionIn, db: Session = Depends(get_db),
                     principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    return agent_service.add_subscription(db, agent_id, data)


@router.delete("/{agent_id}/subscriptions/{subscription_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Remove a subscription rule")
def delete_subscription(agent_id: str, subscription_id: str, db: Session = Depends(get_db),
                        principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    agent_service.delete_subscription(db, agent_id, subscription_id)
