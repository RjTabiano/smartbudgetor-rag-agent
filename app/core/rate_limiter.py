"""Rate limiting middleware for the FastAPI application."""

import time
import logging
from typing import Dict, Optional, Tuple
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.core.config import settings
from app.core.exceptions import RateLimitException

logger = logging.getLogger(__name__)


class InMemoryRateLimiter:
    """In-memory rate limiter using sliding window algorithm."""
    
    def __init__(self, requests_per_window: int, window_seconds: int):
        """Initialize the rate limiter.
        
        Args:
            requests_per_window: Maximum requests allowed per window
            window_seconds: Time window in seconds
        """
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
        self.client_requests: Dict[str, deque] = defaultdict(deque)
        self.lock = Lock()
    
    def is_allowed(self, client_id: str) -> Tuple[bool, Optional[int]]:
        """Check if a request is allowed for the client.
        
        Args:
            client_id: Unique identifier for the client
            
        Returns:
            Tuple of (is_allowed, retry_after_seconds)
        """
        current_time = time.time()
        
        with self.lock:
            # Get client's request history
            requests = self.client_requests[client_id]
            
            # Remove old requests outside the window
            while requests and requests[0] <= current_time - self.window_seconds:
                requests.popleft()
            
            # Check if limit is exceeded
            if len(requests) >= self.requests_per_window:
                # Calculate retry after time
                oldest_request = requests[0]
                retry_after = int(oldest_request + self.window_seconds - current_time) + 1
                return False, retry_after
            
            # Add current request
            requests.append(current_time)
            return True, None
    
    def get_client_stats(self, client_id: str) -> Dict[str, int]:
        """Get statistics for a client.
        
        Args:
            client_id: Unique identifier for the client
            
        Returns:
            Dictionary with client statistics
        """
        current_time = time.time()
        
        with self.lock:
            requests = self.client_requests[client_id]
            
            # Remove old requests
            while requests and requests[0] <= current_time - self.window_seconds:
                requests.popleft()
            
            return {
                "requests_in_window": len(requests),
                "requests_remaining": max(0, self.requests_per_window - len(requests)),
                "window_seconds": self.window_seconds,
                "reset_time": int(requests[0] + self.window_seconds) if requests else int(current_time)
            }
    
    def clear_client(self, client_id: str) -> None:
        """Clear rate limit data for a client.
        
        Args:
            client_id: Unique identifier for the client
        """
        with self.lock:
            if client_id in self.client_requests:
                del self.client_requests[client_id]
    
    def cleanup_old_entries(self) -> None:
        """Clean up old entries to prevent memory leaks."""
        current_time = time.time()
        
        with self.lock:
            clients_to_remove = []
            
            for client_id, requests in self.client_requests.items():
                # Remove old requests
                while requests and requests[0] <= current_time - self.window_seconds:
                    requests.popleft()
                
                # Mark empty clients for removal
                if not requests:
                    clients_to_remove.append(client_id)
            
            # Remove empty clients
            for client_id in clients_to_remove:
                del self.client_requests[client_id]
            
            if clients_to_remove:
                logger.debug(f"Cleaned up {len(clients_to_remove)} inactive rate limit entries")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware for FastAPI."""
    
    def __init__(
        self,
        app,
        requests_per_window: Optional[int] = None,
        window_seconds: Optional[int] = None,
        exempt_paths: Optional[list] = None
    ):
        """Initialize the rate limiting middleware.
        
        Args:
            app: FastAPI application
            requests_per_window: Maximum requests per window (defaults to settings)
            window_seconds: Window size in seconds (defaults to settings)
            exempt_paths: List of paths to exempt from rate limiting
        """
        super().__init__(app)
        
        self.requests_per_window = requests_per_window or settings.rate_limit_requests
        self.window_seconds = window_seconds or settings.rate_limit_window
        self.exempt_paths = exempt_paths or ["/health", "/", "/docs", "/openapi.json"]
        
        self.rate_limiter = InMemoryRateLimiter(
            self.requests_per_window,
            self.window_seconds
        )
        
        logger.info(
            f"Rate limiting enabled: {self.requests_per_window} requests per {self.window_seconds}s window"
        )
    
    def get_client_id(self, request: Request) -> str:
        """Extract client identifier from request.
        
        Args:
            request: FastAPI request object
            
        Returns:
            Client identifier string
        """
        # Try to get real IP from headers (for reverse proxy setups)
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            # Take the first IP in the chain
            client_ip = forwarded_for.split(",")[0].strip()
        else:
            client_ip = request.client.host if request.client else "unknown"
        
        # You could also include user agent or other identifiers
        # user_agent = request.headers.get("User-Agent", "")
        # return f"{client_ip}:{hash(user_agent) % 10000}"
        
        return client_ip
    
    def is_exempt_path(self, path: str) -> bool:
        """Check if a path is exempt from rate limiting.
        
        Args:
            path: Request path
            
        Returns:
            True if path is exempt
        """
        return any(path.startswith(exempt_path) for exempt_path in self.exempt_paths)
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """Process request with rate limiting.
        
        Args:
            request: FastAPI request object
            call_next: Next middleware in chain
            
        Returns:
            Response object
        """
        # Skip rate limiting for exempt paths
        if self.is_exempt_path(request.url.path):
            return await call_next(request)
        
        # Get client identifier
        client_id = self.get_client_id(request)
        
        # Check rate limit
        is_allowed, retry_after = self.rate_limiter.is_allowed(client_id)
        
        if not is_allowed:
            logger.warning(
                f"Rate limit exceeded for client {client_id} on {request.method} {request.url.path}"
            )
            
            # Create rate limit exception
            raise RateLimitException(
                message=f"Rate limit exceeded. Try again in {retry_after} seconds.",
                retry_after=retry_after,
                limit=self.requests_per_window,
                window=self.window_seconds
            )
        
        # Get client stats for response headers
        stats = self.rate_limiter.get_client_stats(client_id)
        
        # Process request
        response = await call_next(request)
        
        # Add rate limit headers
        response.headers["X-RateLimit-Limit"] = str(self.requests_per_window)
        response.headers["X-RateLimit-Remaining"] = str(stats["requests_remaining"])
        response.headers["X-RateLimit-Reset"] = str(stats["reset_time"])
        response.headers["X-RateLimit-Window"] = str(self.window_seconds)
        
        return response


class RateLimitManager:
    """Manager for rate limiting operations."""
    
    def __init__(self, rate_limiter: InMemoryRateLimiter):
        """Initialize the rate limit manager.
        
        Args:
            rate_limiter: Rate limiter instance
        """
        self.rate_limiter = rate_limiter
    
    def get_client_info(self, client_id: str) -> Dict[str, int]:
        """Get rate limit information for a client.
        
        Args:
            client_id: Client identifier
            
        Returns:
            Dictionary with client rate limit info
        """
        return self.rate_limiter.get_client_stats(client_id)
    
    def reset_client_limit(self, client_id: str) -> bool:
        """Reset rate limit for a specific client.
        
        Args:
            client_id: Client identifier
            
        Returns:
            True if reset was successful
        """
        try:
            self.rate_limiter.clear_client(client_id)
            logger.info(f"Reset rate limit for client: {client_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to reset rate limit for client {client_id}: {str(e)}")
            return False
    
    def cleanup_old_entries(self) -> None:
        """Clean up old rate limit entries."""
        self.rate_limiter.cleanup_old_entries()
    
    def get_global_stats(self) -> Dict[str, int]:
        """Get global rate limiting statistics.
        
        Returns:
            Dictionary with global statistics
        """
        with self.rate_limiter.lock:
            active_clients = len(self.rate_limiter.client_requests)
            total_requests = sum(
                len(requests) for requests in self.rate_limiter.client_requests.values()
            )
            
            return {
                "active_clients": active_clients,
                "total_requests_in_window": total_requests,
                "requests_per_window": self.rate_limiter.requests_per_window,
                "window_seconds": self.rate_limiter.window_seconds
            }