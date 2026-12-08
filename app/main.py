from contextlib import asynccontextmanager
from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.config import DATABASE_URL
from app.agent import create_negotiation_agent
from psycopg_pool import AsyncConnectionPool
from psycopg.rows import dict_row

# Router definition
router = APIRouter(prefix="/api")

class ChatRequest(BaseModel):
    thread_id: str
    message: str

class ChatResponse(BaseModel):
    response: str

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    # Ensure agent_graph is initialized on the app state
    if not hasattr(app.state, "agent_graph"):
        raise HTTPException(status_code=500, detail="Agent graph is not initialized on the server.")
        
    config = {"configurable": {"thread_id": request.thread_id}}
    
    try:
        # Invoke the LangGraph agent
        result = await app.state.agent_graph.ainvoke(
            {"messages": [{"role": "user", "content": request.message}]},
            config=config
        )
        
        # Extract the last message from the assistant
        last_msg = result["messages"][-1]
        response_content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        
        return ChatResponse(response=response_content)
    except Exception as e:
        print(f"[ERROR] Error during agent invoke: {e}")
        raise HTTPException(status_code=500, detail=str(e))

async def ping_connection(conn):
    # Perform a quick query to ensure the connection is active
    await conn.execute("SELECT 1")

@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    postgres_saver = None
    pool = None
    
    if DATABASE_URL:
        try:
            print(f"[INFO] Connecting to PostgreSQL database pool...")
            pool = AsyncConnectionPool(
                conninfo=DATABASE_URL,
                min_size=1,
                max_size=10,
                max_idle=30,
                check=ping_connection,
                kwargs={"autocommit": True, "row_factory": dict_row},
                open=False
            )
            await pool.open()
            postgres_saver = AsyncPostgresSaver(pool)
        except Exception as e:
            print(f"[WARNING] Failed to initialize PostgreSQL checkpointer pool: {e}")
            print("[INFO] Falling back to MemorySaver (in-memory persistence)...")
            postgres_saver = None

    if postgres_saver:
        try:
            print("[INFO] PostgreSQL connection established. Running setup() for tables...")
            await postgres_saver.setup()
            print("[INFO] PostgreSQL checkpointer setup complete.")
            fastapi_app.state.agent_graph = create_negotiation_agent(postgres_saver)
            yield
        except Exception as e:
            print(f"[WARNING] Failed to connect/setup PostgreSQL: {e}")
            print("[INFO] Falling back to MemorySaver (in-memory persistence)...")
            checkpointer = MemorySaver()
            fastapi_app.state.agent_graph = create_negotiation_agent(checkpointer)
            yield
        finally:
            if pool:
                print("[INFO] Closing PostgreSQL connection pool...")
                await pool.close()
    else:
        print("[INFO] No PostgreSQL checkpointer configured. Using MemorySaver (in-memory)...")
        checkpointer = MemorySaver()
        fastapi_app.state.agent_graph = create_negotiation_agent(checkpointer)
        yield

# FastAPI App setup
app = FastAPI(
    title="Closr API",
    lifespan=lifespan
)

# Enable CORS for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # Set to True only if specifying explicit origins (cannot be "*" with True)
    allow_methods=["*"],
    allow_headers=["*"],
)


# Root endpoint
@app.get("/")
def read_root():
    return {"message": "Welcome to the Client Negotiation Practice Agent API!"}

# Health endpoint
@app.get("/health")
def health():
    db_type = "PostgreSQL" if DATABASE_URL else "MemorySaver (Local Development)"
    return {
        "status": "healthy",
        "checkpointer_fallback_active": not bool(DATABASE_URL),
        "configured_storage": db_type
    }

# Register routes
app.include_router(router)
