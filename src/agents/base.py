"""Base agent contract with latency tracking, timeout handling, and fail-closed safety."""

from __future__ import annotations

import concurrent.futures
import time
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from src.models import AgentResult

T = TypeVar("T")


class BaseAgent(ABC, Generic[T]):
    """Abstract base class for all portfolio system agents."""

    def __init__(
        self,
        name: str,
        timeout_sec: float = 5.0,
        enforce_thread_timeout: bool = False,
    ) -> None:
        self.name = name
        self.timeout_sec = timeout_sec
        self.enforce_thread_timeout = enforce_thread_timeout

    @abstractmethod
    def run(self, *args, **kwargs) -> T:
        """Execute core agent logic and return typed output."""

    def execute(self, *args, **kwargs) -> AgentResult[T]:
        """Run agent with strict exception catching, timeout enforcement, and latency capture."""
        start_ns = time.perf_counter_ns()
        try:
            if self.enforce_thread_timeout:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(self.run, *args, **kwargs)
                    output = future.result(timeout=self.timeout_sec)
            else:
                output = self.run(*args, **kwargs)
            elapsed_ns = time.perf_counter_ns() - start_ns
            if elapsed_ns > int(self.timeout_sec * 1_000_000_000):
                return AgentResult(
                    agent_name=self.name,
                    success=False,
                    output=None,
                    error=f"Agent {self.name} exceeded timeout ({self.timeout_sec}s)",
                    latency_ns=elapsed_ns,
                )
            if output is None:
                return AgentResult(
                    agent_name=self.name,
                    success=False,
                    output=None,
                    error=f"Agent {self.name} returned None (fail-closed)",
                    latency_ns=elapsed_ns,
                )
            return AgentResult(
                agent_name=self.name,
                success=True,
                output=output,
                error=None,
                latency_ns=elapsed_ns,
            )
        except concurrent.futures.TimeoutError:
            elapsed_ns = time.perf_counter_ns() - start_ns
            return AgentResult(
                agent_name=self.name,
                success=False,
                output=None,
                error=f"Agent {self.name} timed out after {self.timeout_sec}s",
                latency_ns=elapsed_ns,
            )
        except Exception as exc:  # fail-closed on any agent crash or malformed state
            elapsed_ns = time.perf_counter_ns() - start_ns
            return AgentResult(
                agent_name=self.name,
                success=False,
                output=None,
                error=f"{type(exc).__name__}: {exc}",
                latency_ns=elapsed_ns,
            )
