//! Model families served by the runtime. Each architecture maps its graph
//! onto the planner, pool, and endpoint contracts; nothing here reads
//! storage directly except through a `WeightSource`.
pub mod llama;
