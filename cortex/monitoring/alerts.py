"""Alert system for anomaly detection and notification."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Alert:
    """An alert event."""
    id: str
    name: str
    severity: AlertSeverity
    message: str
    value: float
    threshold: float
    timestamp: float = field(default_factory=time.time)
    resolved: bool = False
    resolved_at: Optional[float] = None


@dataclass
class AlertRule:
    """An alert rule definition."""
    name: str
    metric: str
    condition: str  # "gt", "lt", "eq"
    threshold: float
    severity: AlertSeverity
    message_template: str
    cooldown_seconds: float = 300.0
    last_fired: float = 0.0


class AlertManager:
    """Alert manager for monitoring anomalies and sending notifications.

    Supports configurable alert rules, multiple notification channels,
    and alert deduplication with cooldown periods.
    """

    def __init__(self):
        self._rules: list[AlertRule] = []
        self._alerts: list[Alert] = []
        self._handlers: list[Callable[[Alert], None]] = []
        self._alert_counter = 0

    def add_rule(self, rule: AlertRule) -> None:
        """Add an alert rule."""
        self._rules.append(rule)
        logger.info("alert_rule_added", name=rule.name, metric=rule.metric)

    def add_handler(self, handler: Callable[[Alert], None]) -> None:
        """Add an alert notification handler."""
        self._handlers.append(handler)

    def evaluate(self, metric_name: str, value: float) -> list[Alert]:
        """Evaluate all rules against a metric value.

        Returns:
            List of fired alerts
        """
        fired = []

        for rule in self._rules:
            if rule.metric != metric_name:
                continue

            # Check cooldown
            if time.time() - rule.last_fired < rule.cooldown_seconds:
                continue

            # Evaluate condition
            triggered = False
            if rule.condition == "gt" and value > rule.threshold:
                triggered = True
            elif rule.condition == "lt" and value < rule.threshold:
                triggered = True
            elif rule.condition == "eq" and value == rule.threshold:
                triggered = True

            if triggered:
                self._alert_counter += 1
                alert = Alert(
                    id=f"alert_{self._alert_counter}",
                    name=rule.name,
                    severity=rule.severity,
                    message=rule.message_template.format(value=value, threshold=rule.threshold),
                    value=value,
                    threshold=rule.threshold,
                )

                self._alerts.append(alert)
                rule.last_fired = time.time()
                fired.append(alert)

                # Notify handlers
                for handler in self._handlers:
                    try:
                        handler(alert)
                    except Exception as e:
                        logger.error("alert_handler_failed", error=str(e))

                logger.warning(
                    "alert_fired",
                    alert_id=alert.id,
                    name=alert.name,
                    severity=alert.severity.value,
                )

        return fired

    def get_active_alerts(self) -> list[Alert]:
        """Get all unresolved alerts."""
        return [a for a in self._alerts if not a.resolved]

    def resolve_alert(self, alert_id: str) -> bool:
        """Resolve an alert by ID."""
        for alert in self._alerts:
            if alert.id == alert_id:
                alert.resolved = True
                alert.resolved_at = time.time()
                logger.info("alert_resolved", alert_id=alert_id)
                return True
        return False

    def get_alert_history(self, limit: int = 100) -> list[Alert]:
        """Get recent alert history."""
        return self._alerts[-limit:]
