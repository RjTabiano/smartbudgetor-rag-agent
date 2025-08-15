"""Timeout and retry utilities for external service calls."""

import asyncio
import logging
import time
from typing import Any, Callable, Optional, Type, Union, List
from functools import wraps

from app.core.config import settings
from app.core.exceptions import TimeoutException, ExternalServiceException

logger = logging.getLogger(__name__)


class RetryConfig:
    """Configuration for retry behavior."""
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        backoff_factor: float = 2.0,
        max_delay: float = 60.0,
        jitter: bool = True
    ):
        """Initialize retry configuration.
        
        Args:
            max_retries: Maximum number of retry attempts
            base_delay: Base delay between retries in seconds
            backoff_factor: Exponential backoff multiplier
            max_delay: Maximum delay between retries
            jitter: Whether to add random jitter to delays
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay
        self.jitter = jitter


def calculate_delay(attempt: int, config: RetryConfig) -> float:
    """Calculate delay for retry attempt.
    
    Args:
        attempt: Current attempt number (0-based)
        config: Retry configuration
        
    Returns:
        Delay in seconds
    """
    delay = config.base_delay * (config.backoff_factor ** attempt)
    delay = min(delay, config.max_delay)
    
    if config.jitter:
        import random
        # Add up to 25% jitter
        jitter_amount = delay * 0.25 * random.random()
        delay += jitter_amount
    
    return delay


async def with_timeout(
    coro,
    timeout_seconds: float,
    operation_name: str = "operation"
) -> Any:
    """Execute a coroutine with timeout.
    
    Args:
        coro: Coroutine to execute
        timeout_seconds: Timeout in seconds
        operation_name: Name of the operation for error messages
        
    Returns:
        Result of the coroutine
        
    Raises:
        TimeoutException: If operation times out
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        raise TimeoutException(
            message=f"Operation '{operation_name}' timed out after {timeout_seconds} seconds",
            operation=operation_name,
            timeout_seconds=timeout_seconds
        )


async def with_retry(
    func: Callable,
    *args,
    retry_config: Optional[RetryConfig] = None,
    retryable_exceptions: Optional[List[Type[Exception]]] = None,
    operation_name: str = "operation",
    **kwargs
) -> Any:
    """Execute a function with retry logic.
    
    Args:
        func: Function to execute (can be sync or async)
        *args: Arguments to pass to the function
        retry_config: Retry configuration
        retryable_exceptions: List of exceptions that should trigger retries
        operation_name: Name of the operation for logging
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        Result of the function
        
    Raises:
        Exception: The last exception if all retries fail
    """
    config = retry_config or RetryConfig(
        max_retries=settings.max_retries,
        base_delay=settings.retry_delay,
        backoff_factor=settings.retry_backoff_factor
    )
    
    # Default retryable exceptions
    if retryable_exceptions is None:
        retryable_exceptions = [
            ConnectionError,
            TimeoutError,
            asyncio.TimeoutError,
            ExternalServiceException
        ]
    
    last_exception = None
    
    for attempt in range(config.max_retries + 1):
        try:
            # Execute function (handle both sync and async)
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            if attempt > 0:
                logger.info(f"Operation '{operation_name}' succeeded on attempt {attempt + 1}")
            
            return result
            
        except Exception as e:
            last_exception = e
            
            # Check if this is the last attempt
            if attempt == config.max_retries:
                logger.error(
                    f"Operation '{operation_name}' failed after {config.max_retries + 1} attempts: {str(e)}"
                )
                break
            
            # Check if exception is retryable
            if not any(isinstance(e, exc_type) for exc_type in retryable_exceptions):
                logger.error(f"Non-retryable error in operation '{operation_name}': {str(e)}")
                break
            
            # Calculate delay and wait
            delay = calculate_delay(attempt, config)
            logger.warning(
                f"Operation '{operation_name}' failed on attempt {attempt + 1}: {str(e)}. "
                f"Retrying in {delay:.2f} seconds..."
            )
            
            await asyncio.sleep(delay)
    
    # Re-raise the last exception
    raise last_exception


def timeout_retry(
    timeout_seconds: Optional[float] = None,
    retry_config: Optional[RetryConfig] = None,
    retryable_exceptions: Optional[List[Type[Exception]]] = None,
    operation_name: Optional[str] = None
):
    """Decorator for adding timeout and retry to async functions.
    
    Args:
        timeout_seconds: Timeout for each attempt
        retry_config: Retry configuration
        retryable_exceptions: List of exceptions that should trigger retries
        operation_name: Name of the operation for logging
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            op_name = operation_name or func.__name__
            
            async def execute_with_timeout():
                if timeout_seconds:
                    return await with_timeout(
                        func(*args, **kwargs),
                        timeout_seconds,
                        op_name
                    )
                else:
                    return await func(*args, **kwargs)
            
            return await with_retry(
                execute_with_timeout,
                retry_config=retry_config,
                retryable_exceptions=retryable_exceptions,
                operation_name=op_name
            )
        
        return wrapper
    return decorator


class CircuitBreaker:
    """Circuit breaker pattern implementation for external services."""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception
    ):
        """Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Time to wait before trying to close circuit
            expected_exception: Exception type that counts as failure
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "closed"  # closed, open, half-open
    
    def _should_attempt_reset(self) -> bool:
        """Check if circuit should attempt to reset."""
        return (
            self.state == "open" and
            self.last_failure_time and
            time.time() - self.last_failure_time >= self.recovery_timeout
        )
    
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function through circuit breaker.
        
        Args:
            func: Function to execute
            *args: Arguments to pass to function
            **kwargs: Keyword arguments to pass to function
            
        Returns:
            Result of function execution
            
        Raises:
            ExternalServiceException: If circuit is open
            Exception: Any exception from the function
        """
        # Check if circuit should attempt reset
        if self._should_attempt_reset():
            self.state = "half-open"
            logger.info("Circuit breaker attempting reset (half-open state)")
        
        # If circuit is open, fail fast
        if self.state == "open":
            raise ExternalServiceException(
                message="Circuit breaker is open - service unavailable",
                service_name="circuit_breaker",
                details={
                    "failure_count": self.failure_count,
                    "last_failure_time": self.last_failure_time,
                    "recovery_timeout": self.recovery_timeout
                }
            )
        
        try:
            # Execute function
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            # Success - reset circuit if it was half-open
            if self.state == "half-open":
                self.state = "closed"
                self.failure_count = 0
                logger.info("Circuit breaker reset to closed state")
            
            return result
            
        except self.expected_exception as e:
            # Handle expected failures
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
                logger.error(
                    f"Circuit breaker opened after {self.failure_count} failures. "
                    f"Will retry after {self.recovery_timeout} seconds."
                )
            
            raise e


# Pre-configured decorators for common operations
def with_embedding_timeout(func: Callable) -> Callable:
    """Decorator for embedding operations with timeout."""
    return timeout_retry(
        timeout_seconds=settings.embedding_timeout,
        operation_name="embedding_operation"
    )(func)


def with_llm_timeout(func: Callable) -> Callable:
    """Decorator for LLM operations with timeout."""
    return timeout_retry(
        timeout_seconds=settings.llm_timeout,
        operation_name="llm_operation"
    )(func)


def with_external_api_timeout(func: Callable) -> Callable:
    """Decorator for external API operations with timeout."""
    return timeout_retry(
        timeout_seconds=settings.external_api_timeout,
        operation_name="external_api_operation"
    )(func)