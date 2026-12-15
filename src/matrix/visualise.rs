#[derive(Debug, PartialEq)]
pub struct Rgb {
    pub red: u8,
    pub green: u8,
    pub blue: u8,
}

#[derive(Debug, thiserror::Error)]
pub enum ColorError {
    #[error("Value must be [0, 1]")]
    OutOfBounds,
}

impl Rgb {
    pub fn br(val: f64) -> Result<Rgb, ColorError> {
        Ok(Hsl::br(val)?.into())
    }
}

pub struct Hsl {
    hue: u16,
    sat: f64,
    lum: f64,
}

impl Hsl {
    pub fn br(val: f64) -> Result<Hsl, ColorError> {
        check_normalised(val)?;
        let hue = 300 + (60.0 * val) as u16;
        Ok(Hsl {
            hue,
            sat: 0.5,
            lum: 0.5,
        })
    }
}

impl From<Hsl> for Rgb {
    fn from(value: Hsl) -> Self {
        Self {
            red: hsl_converter(0, &value),
            green: hsl_converter(8, &value),
            blue: hsl_converter(4, &value),
        }
    }
}

fn hsl_converter(n: u8, hsl: &Hsl) -> u8 {
    let n = n as f64;
    let k = (n + hsl.hue as f64 / 30f64) % 12f64;
    let a = hsl.sat * f64::min(hsl.lum, 1f64 - hsl.lum);
    let value = hsl.lum - a * f64::max(-1f64, f64::min(k - 3f64, f64::min(9f64 - k, 1f64)));
    value as u8
}

fn check_normalised(val: f64) -> Result<(), ColorError> {
    if val > 1f64 || val < -1f64 || val.is_nan() {
        return Err(ColorError::OutOfBounds);
    }
    Ok(())
}

#[cfg(test)]
mod test {
    use super::*;

    mod check_normalised {
        use super::*;

        #[test]
        fn neg_infty_rejected() {
            assert!(check_normalised(f64::NEG_INFINITY).is_err());
        }

        #[test]
        fn next_down_from_neg_one_rejected() {
            assert!(check_normalised(-1f64.next_up()).is_err());
        }

        #[test]
        fn neg_one_accepted() {
            assert!(check_normalised(-1f64).is_ok());
        }

        #[test]
        fn zero_accepted() {
            assert!(check_normalised(0f64).is_ok());
        }

        #[test]
        fn one_accepted() {
            assert!(check_normalised(1f64).is_ok());
        }

        #[test]
        fn one_up_from_one_rejected() {
            assert!(check_normalised(1f64.next_up()).is_err());
        }

        #[test]
        fn infty_rejected() {
            assert!(check_normalised(f64::INFINITY).is_err());
        }

        #[test]
        fn nan_rejected() {
            assert!(check_normalised(f64::NAN).is_err());
        }
    }

    mod rgb {
        use super::*;

        mod br {
            use super::*;

            #[test]
            fn zero_returns_black() {
                let val = Rgb::br(0f64).unwrap();
                let black = Rgb {
                    red: 0,
                    green: 0,
                    blue: 0,
                };

                assert_eq!(val, black);
            }

            #[test]
            fn one_returns_blue() {
                let val = Rgb::br(1f64).unwrap();
                let blue = Rgb {
                    red: 0,
                    green: 0,
                    blue: 255,
                };

                assert_eq!(val, blue);
            }

            #[test]
            fn neg_one_returns_red() {
                let val = Rgb::br(-1f64).unwrap();
                let red = Rgb {
                    red: 255,
                    green: 0,
                    blue: 0,
                };

                assert_eq!(val, red);
            }

            #[test]
            fn interpolates() {
                let half_blue = Rgb::br(0.5).unwrap();
                let half_red = Rgb::br(-0.5).unwrap();

                assert_eq!(
                    half_blue,
                    Rgb {
                        red: 0,
                        green: 0,
                        blue: (255f64 / 2f64) as u8,
                    }
                );
                assert_eq!(
                    half_red,
                    Rgb {
                        red: (255f64 / 2f64) as u8,
                        green: 0,
                        blue: 0
                    }
                );
            }
        }
    }
}
