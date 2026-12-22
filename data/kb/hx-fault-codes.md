---
title: Voltara HX Fault Code Reference
journey: triage
product: hx
allowed_roles: technician,supervisor
url: kb://hx-fault-codes
---
# E42 Inverter overtemperature
E42 means the heatsink temperature exceeded 85 C and the inverter has derated or stopped. Check that the cooling fan is spinning and the air filter is not blocked. Clean or replace the fan filter, part number HX-FLT-10. Confirm the 300 mm clearance above and below the unit. Clear the fault from the Voltara Service app. If E42 returns within 24 hours, replace the fan assembly HX-FAN-04.

# E17 DC insulation fault
E17 means the insulation resistance between the PV array and earth is below 100 kOhm. WARNING: Treat all DC conductors as live. Open the DC isolator. Measure insulation resistance of each string with a 1000 V insulation tester. A string below 1 MOhm has damaged cable or a faulty connector and must be repaired before restart.

# E08 Grid voltage out of range
E08 means the grid voltage measured at the AC terminals is outside the limits of the selected grid code. Measure the voltage at the AC terminals. If the voltage is normal, check that the correct grid code was set during commissioning. If the grid voltage is abnormal, the fault is on the utility side and the inverter will reconnect automatically.

# E55 Fan failure
E55 means the cooling fan is not reporting speed. Isolate AC and DC power and wait 5 minutes for capacitors to discharge. Check the fan connector J7 on the control board. Replace the fan assembly HX-FAN-04 if the connector is secure.
