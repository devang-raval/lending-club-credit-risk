"""
Quick check that Databricks Connect can reach your workspace.

Prereqs:
  1. setup.ps1 run with -Databricks (installs databricks-connect)
  2. Signed in through the Databricks VS Code extension, or a profile in
     ~/.databrickscfg

Usage:
    python src/check_databricks.py
"""
from databricks.connect import DatabricksSession

spark = DatabricksSession.builder.serverless().getOrCreate()
print("Connected. Spark version:", spark.version)
spark.range(5).show()
print("Catalogs you can see:")
spark.sql("SHOW CATALOGS").show()
